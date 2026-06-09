#include "signaling_server.hpp"
#include "options.hpp"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iostream>

#include <rtc/rtc.hpp>
#include <httplib.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using namespace std::chrono_literals;

class HttpImpl {
public:
    httplib::Server svr;
};

static void addCors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Headers", "*");
    res.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
}

SignalingServer::SignalingServer() = default;
SignalingServer::~SignalingServer() { stop(); }

bool SignalingServer::start(int port) {
    http_ = std::make_unique<HttpImpl>();
    auto& svr = http_->svr;

    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        addCors(res);
    });

    svr.Post("/offer", [this](const httplib::Request& req, httplib::Response& res) {
        addCors(res);
        try {
            std::string answer = handleOffer(req.body);
            res.set_content(answer, "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.Post("/illumination", [this](const httplib::Request& req, httplib::Response& res) {
        addCors(res);
        if (!illumFn_) { res.status = 500; return; }
        double flood = 0, laser = 0; bool hasF = false, hasL = false;
        try {
            auto j = json::parse(req.body);
            if (j.contains("flood") && !j["flood"].is_null()) { flood = j["flood"].get<double>(); hasF = true; }
            if (j.contains("laser") && !j["laser"].is_null()) { laser = j["laser"].get<double>(); hasL = true; }
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        bool ok = illumFn_(hasF ? &flood : nullptr, hasL ? &laser : nullptr, err);
        if (!ok) {
            res.status = err.find("not ready") != std::string::npos ? 409 : 500;
            res.set_content(json({{"ok", false}, {"error", err}}).dump(), "application/json");
            return;
        }
        json applied;
        if (hasF) applied["flood"] = flood;
        if (hasL) applied["laser"] = laser;
        res.set_content(json({{"ok", true}, {"applied", applied}}).dump(), "application/json");
    });

    svrThread_ = std::thread([this, port]() {
        std::cout << "Signaling server listening on :" << port << "\n";
        http_->svr.listen("0.0.0.0", port);
    });
    return true;
}

void SignalingServer::stop() {
    if (http_) http_->svr.stop();
    if (svrThread_.joinable()) svrThread_.join();
    std::lock_guard<std::mutex> lk(mtx_);
    track_.reset();
    pc_.reset();
    http_.reset();
}

std::string SignalingServer::handleOffer(const std::string& body) {
    auto j = json::parse(body);
    std::string sdp = j.at("sdp").get<std::string>();
    std::string type = j.value("type", "offer");

    // (Re)build the depth pipeline for the requested backend before answering.
    Options opt = Options::fromOfferBody(body);
    if (ensureFn_ && !ensureFn_(opt.depth_backend))
        throw std::runtime_error("failed to start pipeline");

    std::lock_guard<std::mutex> lk(mtx_);

    // Single client: drop any previous peer connection.
    track_.reset();
    pc_.reset();
    trackOpen_ = false;

    rtc::Configuration config;
    // No STUN -> host candidates only -> ICE gathering completes instantly on
    // localhost/LAN, so we can return the answer synchronously.
    config.disableAutoNegotiation = true;

    pc_ = std::make_shared<rtc::PeerConnection>(config);

    auto gatherDone = std::make_shared<std::condition_variable>();
    auto gatherMtx = std::make_shared<std::mutex>();
    auto gathered = std::make_shared<bool>(false);
    pc_->onGatheringStateChange([=](rtc::PeerConnection::GatheringState state) {
        if (state == rtc::PeerConnection::GatheringState::Complete) {
            std::lock_guard<std::mutex> g(*gatherMtx);
            *gathered = true;
            gatherDone->notify_all();
        }
    });
    pc_->onStateChange([this](rtc::PeerConnection::State state) {
        std::cout << "PC state: " << state << "\n";
    });

    rtc::Description offer(sdp, type);
    pc_->setRemoteDescription(offer);

    // Find the offered video media and reciprocate it (recvonly -> sendonly,
    // matching codec/payload-type/profile that TouchDesigner offered).
    bool added = false;
    for (int i = 0; i < offer.mediaCount(); ++i) {
        auto m = offer.media(i);
        if (!std::holds_alternative<rtc::Description::Media*>(m)) continue;
        auto* media = std::get<rtc::Description::Media*>(m);
        if (media->type() != "video") continue;

        auto recip = media->reciprocate();
        recip.setDirection(rtc::Description::Direction::SendOnly);
        const uint32_t ssrc = 42;
        recip.addSSRC(ssrc, "video-stream");
        // Pick the H264 payload type specifically (an offer may list VP8 first).
        payloadType_ = -1;
        for (int pt : recip.payloadTypes()) {
            auto* rm = recip.rtpMap(pt);
            if (rm && rm->format == "H264") { payloadType_ = pt; break; }
        }
        if (payloadType_ < 0) throw std::runtime_error("offer has no H264 codec");

        track_ = pc_->addTrack(recip);
        auto rtpConfig = std::make_shared<rtc::RtpPacketizationConfig>(
            ssrc, "video-stream", payloadType_, rtc::H264RtpPacketizer::ClockRate);
        auto packetizer = std::make_shared<rtc::H264RtpPacketizer>(
            rtc::NalUnit::Separator::StartSequence, rtpConfig);
        packetizer->addToChain(std::make_shared<rtc::RtcpSrReporter>(rtpConfig));
        packetizer->addToChain(std::make_shared<rtc::RtcpNackResponder>());
        track_->setMediaHandler(packetizer);
        track_->onOpen([this]() {
            std::cout << "Track open\n";
            trackOpen_ = true;
            forceIdr_ = true;  // new client -> emit a keyframe immediately
        });
        track_->onClosed([this]() { trackOpen_ = false; });
        added = true;
        break;
    }
    if (!added) throw std::runtime_error("offer has no video media");

    pc_->setLocalDescription();

    // Wait for ICE gathering to finish so the answer carries candidates.
    {
        std::unique_lock<std::mutex> g(*gatherMtx);
        gatherDone->wait_for(g, 3s, [&]() { return *gathered; });
    }

    auto local = pc_->localDescription();
    if (!local) throw std::runtime_error("no local description");
    return json({{"sdp", std::string(local.value())},
                 {"type", local->typeString()}}).dump();
}

void SignalingServer::sendFrame(const std::vector<uint8_t>& annexB, int64_t tsMicros) {
    std::shared_ptr<rtc::Track> track;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        track = track_;
    }
    if (!track || !trackOpen_.load()) return;
    try {
        rtc::binary data(annexB.size());
        std::memcpy(data.data(), annexB.data(), annexB.size());
        track->sendFrame(std::move(data),
                         rtc::FrameInfo(std::chrono::duration<double>(tsMicros / 1e6)));
    } catch (const std::exception& e) {
        std::cerr << "sendFrame failed: " << e.what() << "\n";
    }
}
