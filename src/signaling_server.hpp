#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rtc { class PeerConnection; class Track; }

// HTTP signaling (cpp-httplib) + WebRTC transport (libdatachannel). Keeps the
// Python server's contract so the TouchDesigner whep module + illumination panel
// work unchanged:
//   POST /offer        {sdp,type[,options.depth_backend]} -> {sdp,type}
//   POST /illumination {flood?,laser?}                    -> {ok,applied}
// Single client (latest offer replaces the previous peer connection).
class SignalingServer {
public:
    // Called on each /offer with the requested backend; must (re)build the depth
    // pipeline if needed. Returns false to reject the offer.
    using EnsurePipelineFn = std::function<bool(const std::string& backend)>;
    // Called on /illumination; nullptr args mean "not provided". Returns false +
    // sets err on failure (e.g. device not ready).
    using IlluminationFn =
        std::function<bool(const double* flood, const double* laser, std::string& err)>;

    SignalingServer();
    ~SignalingServer();

    void setEnsurePipeline(EnsurePipelineFn f) { ensureFn_ = std::move(f); }
    void setIllumination(IlluminationFn f) { illumFn_ = std::move(f); }

    bool start(int port);
    void stop();

    bool hasOpenTrack() const { return trackOpen_.load(); }
    // Send one H.264 Annex-B frame to the connected peer (no-op if none).
    void sendFrame(const std::vector<uint8_t>& annexB, int64_t tsMicros);
    // True once after each (re)connect, so the caller forces an IDR.
    bool consumeForceIdr() { return forceIdr_.exchange(false); }

private:
    std::string handleOffer(const std::string& body);

    EnsurePipelineFn ensureFn_;
    IlluminationFn illumFn_;

    std::mutex mtx_;
    std::shared_ptr<rtc::PeerConnection> pc_;
    std::shared_ptr<rtc::Track> track_;
    int payloadType_ = 96;

    std::atomic<bool> trackOpen_{false};
    std::atomic<bool> forceIdr_{false};

    std::unique_ptr<class HttpImpl> http_;  // hides httplib from this header
    std::thread svrThread_;
};
