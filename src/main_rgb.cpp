#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>

#include "color_pipeline.hpp"
#include "rtsp_output.hpp"
#include "control_server.hpp"

namespace {
std::atomic<bool> g_run{true};
void onSignal(int) { g_run = false; }
std::string exeDir() {
    char buf[MAX_PATH];
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf);
    auto s = p.find_last_of("\\/");
    return s == std::string::npos ? std::string(".") : p.substr(0, s);
}
struct RgbCfg { int w = 1280, h = 720, fps = 30; };

struct SensorCfg { int w, h; float maxFps; };

// Enumerate CAM_A's advertised sensor configs once, via a throwaway pipeline whose
// device handle is released (pipeline destroyed) before the real color pipeline builds.
// Used to clamp a requested fps to what the sensor can actually deliver at a resolution.
std::vector<SensorCfg> queryCamAConfigs() {
    std::vector<SensorCfg> out;
    try {
        dai::Pipeline probe;
        auto dev = probe.getDefaultDevice();
        for (const auto& cf : dev->getConnectedCameraFeatures()) {
            if (cf.socket != dai::CameraBoardSocket::CAM_A) continue;
            for (const auto& c : cf.configs)
                out.push_back({(int)c.width, (int)c.height, c.maxFps});
        }
    } catch (const std::exception& e) {
        std::cerr << "CAM_A config probe failed: " << e.what() << "\n";
    }
    return out;
}

// Clamp fps to the highest maxFps advertised for an exact (w,h) sensor config. If the
// resolution isn't found (or configs unknown), leave fps untouched.
int snapFps(const std::vector<SensorCfg>& cfgs, int w, int h, int fps) {
    float best = -1.f;
    for (const auto& c : cfgs)
        if (c.w == w && c.h == h) best = std::max(best, c.maxFps);
    if (best > 0.f && fps > (int)best) return (int)best;
    return fps;
}
}  // namespace

// RGB server (run NON-SIMULTANEOUSLY with the depth server). CAM_A color is
// H.264-ENCODED ON THE OAK (RVC4 hardware encoder); this process just forwards
// the compressed access units to ffmpeg -> RTSP. No host GPU work. So the
// sensor's high frame rates fit the gigabit PoE link. Control on :8080:
// POST /rgb {width,height,fps} reconfigures (rebuild); /shutdown.
// Args: [width] [height] [fps] [rtspUrl]
int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    // Diagnostic: print CAM_A's advertised sensor configs and exit. Run with the OAK
    // free (no server holding the device): rgb_server.exe --probe
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--probe") {
            auto cfgs = queryCamAConfigs();
            std::cout << "CAM_A sensor configs (" << cfgs.size() << "):\n";
            for (const auto& c : cfgs)
                std::cout << "  " << c.w << "x" << c.h << " maxFps=" << c.maxFps << "\n";
            return 0;
        }
    }

    RgbCfg cfg;
    if (argc > 1) cfg.w = std::atoi(argv[1]);
    if (argc > 2) cfg.h = std::atoi(argv[2]);
    if (argc > 3) cfg.fps = std::atoi(argv[3]);
    std::string rgbUrl = (argc > 4) ? argv[4] : "rtsp://127.0.0.1:8554/rgb";
    std::string ffmpeg = exeDir() + "\\ffmpeg.exe";
    if (cfg.w <= 0 || cfg.h <= 0) { cfg.w = 1280; cfg.h = 720; }
    if (cfg.fps <= 0) cfg.fps = 30;

    // What the sensor actually advertises for CAM_A; used to clamp requested fps.
    const auto camCfgs = queryCamAConfigs();
    cfg.fps = snapFps(camCfgs, cfg.w, cfg.h, cfg.fps);

    std::mutex pipeMtx;
    std::shared_ptr<ColorPipeline> pipe;

    auto buildColor = [&](RgbCfg c, std::string& err) -> bool {
        c.fps = snapFps(camCfgs, c.w, c.h, c.fps);  // never ask for more than the sensor gives
        std::lock_guard<std::mutex> lk(pipeMtx);
        if (pipe && pipe->running() && pipe->width() == c.w && pipe->height() == c.h &&
            pipe->fps() == c.fps)
            return true;
        pipe.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(800));
        for (int attempt = 0; attempt < 15; ++attempt) {
            try {
                auto p = std::make_shared<ColorPipeline>();
                p->start(c.w, c.h, c.fps);
                pipe = p;
                return true;
            } catch (const std::exception& e) {
                err = e.what();
                std::cerr << "color pipeline attempt " << attempt << " failed: " << e.what() << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(700));
            }
        }
        pipe.reset();
        return false;
    };

    std::string err;
    if (!buildColor(cfg, err)) { std::cerr << "initial color pipeline failed\n"; return 1; }
    { std::lock_guard<std::mutex> lk(pipeMtx);
      if (pipe) { cfg.w = pipe->width(); cfg.h = pipe->height(); cfg.fps = pipe->fps(); } }

    RtspOutput rtspRgb;
    std::mutex rtspMtx;  // serialize the main-loop write() against live configure()
    if (!rtspRgb.start(ffmpeg, rgbUrl, cfg.fps)) return 1;

    std::mutex cfgMtx;
    ControlServer ctrl;
    ctrl.setRgb([&](bool /*enabled*/, int& w, int& h, int& fps, std::string& e) -> bool {
        RgbCfg c;
        {
            std::lock_guard<std::mutex> lk(cfgMtx);
            if (w > 0) cfg.w = w;
            if (h > 0) cfg.h = h;
            if (fps > 0) cfg.fps = fps;
            c = cfg;
        }
        bool ok = buildColor(c, e);  // res/fps change -> rebuild (single cam, consistent)
        if (ok) {
            // Report what the device actually runs (fps may have been snapped down) and
            // re-target ffmpeg's fixed -r so its timestamps match the new encoder rate.
            int aw = c.w, ah = c.h, af = c.fps;
            { std::lock_guard<std::mutex> lk(pipeMtx);
              if (pipe) { aw = pipe->width(); ah = pipe->height(); af = pipe->fps(); } }
            { std::lock_guard<std::mutex> lk(rtspMtx); rtspRgb.configure(ffmpeg, rgbUrl, af); }
            { std::lock_guard<std::mutex> lk(cfgMtx); cfg.w = aw; cfg.h = ah; cfg.fps = af; }
            w = aw; h = ah; fps = af;
        }
        return ok;
    });
    ctrl.setShutdown([&]() { g_run = false; });
    if (!ctrl.start(8080)) {
        std::cerr << "Control server failed to start on :8080 -- /shutdown and all "
                     "controls will be unavailable.\n";
        return 1;
    }

    std::cout << "RGB server (on-device H264) " << cfg.w << "x" << cfg.h << "@" << cfg.fps
              << " over RTSP. Control on :8080.\n";

    std::vector<uint8_t> pkt;
    while (g_run) {
        std::shared_ptr<ColorPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        bool got = false;
        try {
            got = p->nextEncoded(pkt);
        } catch (const std::exception& e) {
            std::cerr << "encoded frame error: " << e.what() << "\n";
        }
        // Release the pipeline ref BEFORE the (possibly blocking) RTSP write.
        p.reset();
        if (!got) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        { std::lock_guard<std::mutex> lk(rtspMtx);
          rtspRgb.write(pkt); }  // OAK Annex-B H.264 -> ffmpeg -c:v copy -> RTSP
    }

    std::cout << "RGB server shutting down...\n";
    rtspRgb.stop();
    ctrl.stop();
    { std::lock_guard<std::mutex> lk(pipeMtx); pipe.reset(); }
    return 0;
}
