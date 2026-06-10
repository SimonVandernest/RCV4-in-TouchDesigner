#include "control_server.hpp"

#include <iostream>
#include <httplib.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

class HttpCtl { public: httplib::Server svr; };

static void cors(httplib::Response& r) {
    r.set_header("Access-Control-Allow-Origin", "*");
    r.set_header("Access-Control-Allow-Headers", "*");
    r.set_header("Access-Control-Allow-Methods", "POST, OPTIONS");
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

    svr.Post("/shutdown", [this](const httplib::Request&, httplib::Response& res) {
        cors(res);
        res.set_content("{\"ok\":true}", "application/json");
        if (shutdownFn_) shutdownFn_();
    });
    th_ = std::thread([this, port]() {
        std::cout << "Control server listening on :" << port << "\n";
        http_->svr.listen("0.0.0.0", port);
    });
    return true;
}

void ControlServer::stop() {
    if (http_) http_->svr.stop();
    if (th_.joinable()) th_.join();
    http_.reset();
}