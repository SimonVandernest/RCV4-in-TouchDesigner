#include "control_server.hpp"

#include <iostream>
#include <httplib.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

class HttpCtl { public: httplib::Server svr; };

static void cors(httplib::Response& r) {
    r.set_header("Access-Control-Allow-Origin", "*");
    r.set_header("Access-Control-Allow-Headers", "*");
    r.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

ControlServer::ControlServer() = default;
ControlServer::~ControlServer() { stop(); }

bool ControlServer::start(int port) {
    http_ = std::make_unique<HttpCtl>();
    auto& svr = http_->svr;

    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) { cors(res); });

    svr.Post("/illumination", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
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

    svr.Post("/backend", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        if (!backendFn_) { res.status = 500; return; }
        std::string mode = "stereo";
        try {
            auto j = json::parse(req.body);
            if (j.contains("mode")) mode = j["mode"].get<std::string>();
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        bool ok = backendFn_(mode, err);
        res.status = ok ? 200 : 500;
        res.set_content(json({{"ok", ok}, {"backend", mode}, {"error", err}}).dump(), "application/json");
    });

    svr.Post("/rgb", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        if (!rgbFn_) { res.status = 500; return; }
        bool enabled = false; int w = 1920, h = 1080, fps = 30;
        try {
            auto j = json::parse(req.body);
            if (j.contains("enabled")) enabled = j["enabled"].get<bool>();
            if (j.contains("width"))   w   = j["width"].get<int>();
            if (j.contains("height"))  h   = j["height"].get<int>();
            if (j.contains("fps"))     fps = j["fps"].get<int>();
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        bool ok = rgbFn_(enabled, w, h, fps, err);
        res.status = ok ? 200 : 500;
        res.set_content(json({{"ok", ok}, {"enabled", enabled}, {"width", w},
                              {"height", h}, {"fps", fps}, {"error", err}}).dump(),
                        "application/json");
    });

    svr.Post("/disparity", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        if (!disparityFn_) { res.status = 500; return; }
        bool autoNorm = true; float frac = 1.0f;
        try {
            auto j = json::parse(req.body);
            if (j.contains("auto")) autoNorm = j["auto"].get<bool>();
            if (j.contains("max_disparity")) frac = j["max_disparity"].get<float>();
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        bool ok = disparityFn_(autoNorm, frac, err);
        res.status = ok ? 200 : 500;
        res.set_content(json({{"ok", ok}, {"auto", autoNorm}, {"max_disparity", frac},
                              {"error", err}}).dump(), "application/json");
    });

    svr.Post("/extended", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        if (!extendedFn_) { res.status = 500; return; }
        bool enabled = false;
        try {
            auto j = json::parse(req.body);
            if (j.contains("enabled")) enabled = j["enabled"].get<bool>();
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        bool ok = extendedFn_(enabled, err);
        res.status = ok ? 200 : 500;
        res.set_content(json({{"ok", ok}, {"enabled", enabled}, {"error", err}}).dump(),
                        "application/json");
    });

    svr.Post("/pointcloud", [this](const httplib::Request& req, httplib::Response& res) {
        cors(res);
        if (!pointCloudFn_) { res.status = 500; return; }
        float nearMm = 300.f, farMm = 4000.f;
        bool sparse = false;
        std::string unit = "mm", target = "none";
        std::array<float, 16> custom{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        try {
            auto j = json::parse(req.body);
            if (j.contains("near"))   nearMm = j["near"].get<float>();
            if (j.contains("far"))    farMm  = j["far"].get<float>();
            if (j.contains("sparse")) sparse = j["sparse"].get<bool>();
            if (j.contains("unit"))   unit   = j["unit"].get<std::string>();
            if (j.contains("target")) target = j["target"].get<std::string>();
            if (j.contains("matrix")) {
                auto m = j["matrix"];
                if (!m.is_array() || m.size() != 16) throw std::runtime_error("matrix != 16");
                for (int i = 0; i < 16; ++i) custom[i] = m[i].get<float>();
            }
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"ok", false}, {"error", "invalid JSON"}}).dump(), "application/json");
            return;
        }
        std::string err;
        std::array<float, 16> composed{};
        bool ok = pointCloudFn_(nearMm, farMm, sparse, unit, target, custom, composed, err);
        if (!ok) {
            res.status = err.find("not pointcloud") != std::string::npos ? 409 : 500;
            res.set_content(json({{"ok", false}, {"error", err}}).dump(), "application/json");
            return;
        }
        res.set_content(json({{"ok", true}, {"near", nearMm}, {"far", farMm},
                              {"sparse", sparse}, {"unit", unit}, {"target", target},
                              {"matrix", std::vector<float>(composed.begin(), composed.end())}})
                            .dump(),
                        "application/json");
    });

    svr.Get("/intrinsics", [this](const httplib::Request&, httplib::Response& res) {
        cors(res);
        if (!intrinsicsFn_) { res.status = 500; return; }
        std::string body, err;
        if (!intrinsicsFn_(body, err)) {
            res.status = 409;
            res.set_content(json({{"ok", false}, {"error", err}}).dump(), "application/json");
            return;
        }
        res.set_content(body, "application/json");
    });

    svr.Get("/pointcloud/frame", [this](const httplib::Request&, httplib::Response& res) {
        cors(res);
        if (!pcFrameFn_) { res.status = 500; return; }
        std::vector<uint8_t> blob;
        std::string err;
        if (!pcFrameFn_(blob, err)) {
            res.status = 409;
            res.set_content(json({{"ok", false}, {"error", err}}).dump(), "application/json");
            return;
        }
        res.set_content(reinterpret_cast<const char*>(blob.data()), blob.size(),
                        "application/octet-stream");
    });

    svr.Post("/shutdown", [this](const httplib::Request&, httplib::Response& res) {
        cors(res);
        res.set_content("{\"ok\":true}", "application/json");
        if (shutdownFn_) shutdownFn_();
    });
    // Bind synchronously so a failure (e.g. port already in use) is detected here
    // instead of being swallowed by listen() on the background thread. Without this
    // the control API -- including /shutdown -- silently does nothing while we
    // falsely log "listening", which looks exactly like "shutdown does not work".
    if (!svr.bind_to_port("0.0.0.0", port)) {
        std::cerr << "Control server: failed to bind :" << port
                  << " (port already in use?)\n";
        http_.reset();
        return false;
    }
    th_ = std::thread([this, port]() {
        std::cout << "Control server listening on :" << port << "\n";
        http_->svr.listen_after_bind();
    });
    return true;
}

void ControlServer::stop() {
    if (http_) {
        // listen_after_bind() flips is_running_ true asynchronously on th_, and
        // Server::stop() is a no-op while is_running_ is still false -- it would
        // leave the listen socket open and hang the join below forever. Wait for
        // the listener to be ready (or decommissioned) before stopping.
        http_->svr.wait_until_ready();
        http_->svr.stop();
    }
    if (th_.joinable()) th_.join();
    http_.reset();
}