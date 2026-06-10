#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <windows.h>
#include <cuda.h>
#include <opencv2/core/cuda.hpp>

#include "depth_pipeline.hpp"
#include "nvenc_encoder.hpp"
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
}  // namespace

// DEPTH server (run NON-SIMULTANEOUSLY with the RGB server -- single OAK device).
// depthai -> GPU SGBM/stereo -> NVENC H.264 -> ffmpeg(RTSP) -> TouchDesigner.
// Control on :8080: POST /backend {stereo|sgbm}, /illumination {flood,laser},
// /disparity {auto,max_disparity} (live norm), /extended {enabled} (rebuild),
// /shutdown. Args: [backend=stereo|sgbm] [rtspUrl]
int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    std::string backend = (argc > 1) ? argv[1] : "stereo";
    std::string depthUrl = (argc > 2) ? argv[2] : "rtsp://127.0.0.1:8554/live";
    std::string ffmpeg = exeDir() + "\\ffmpeg.exe";
    // FPS must match the real disparity rate (mono cameras run @60fps). A mismatch
    // makes the H.264 SPS signal a coarser timebase than the actual frame cadence,
    // so wallclock timestamps collide (non-monotonic DTS) -> stutter + latency.
    constexpr int W = 1280, H = 800, FPS = 60;

    if (cuInit(0) != CUDA_SUCCESS) { std::cerr << "cuInit failed\n"; return 1; }
    CUdevice dev; CUcontext ctx;
    cuDeviceGet(&dev, 0);
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) {
        std::cerr << "cuDevicePrimaryCtxRetain failed\n"; return 1;
    }
    cuCtxSetCurrent(ctx);
    cv::cuda::setDevice(0);

    NvEncoder encoder;
    if (!encoder.init(ctx, W, H, FPS)) { std::cerr << "NVENC init failed\n"; return 1; }

    std::mutex pipeMtx;
    std::shared_ptr<DepthPipeline> pipe;
    std::atomic<bool> forceIdr{true};
    std::atomic<bool> g_extended{false};  // desired stereo extended-disparity state

    auto buildPipe = [&](const std::string& b, std::string& err) -> bool {
        std::lock_guard<std::mutex> lk(pipeMtx);
        // Skip rebuild if backend AND effective extended-range already match (a stereo
        // extended toggle reuses the same backend but must still rebuild; sgbm range
        // changes live and never reaches here).
        if (pipe && pipe->running() && pipe->backend() == b &&
            pipe->extended() == g_extended.load()) return true;
        pipe.reset();  // device runs one pipeline at a time; release the old first
        std::this_thread::sleep_for(std::chrono::milliseconds(800));  // let the OAK close
        // Time-based retry window: the PoE OAK can take 30-60s to actually release
        // after a close ("No available devices ... in use" until then), so a fixed
        // small attempt count gave up too early and left the server pipeless.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
        for (int attempt = 0; std::chrono::steady_clock::now() < deadline; ++attempt) {
            try {
                auto p = std::make_shared<DepthPipeline>();
                p->start(b, g_extended.load());
                pipe = p;
                forceIdr = true;
                return true;
            } catch (const std::exception& e) {
                err = e.what();
                std::cerr << "pipeline attempt " << attempt << " failed: " << e.what() << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(700));
            }
        }
        pipe.reset();
        return false;
    };

    std::string err;
    if (!buildPipe(backend, err)) { std::cerr << "initial pipeline failed\n"; return 1; }

    RtspOutput rtspDepth;
    if (!rtspDepth.start(ffmpeg, depthUrl, FPS)) return 1;

    ControlServer ctrl;
    ctrl.setIllumination([&](const double* flood, const double* laser, std::string& e) -> bool {
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        auto d = p ? p->device() : nullptr;
        if (!d) { e = "device not ready"; return false; }
        try {
            if (flood) d->setIrFloodLightIntensity((float)std::max(0.0, std::min(1.0, *flood)));
            if (laser) d->setIrLaserDotProjectorIntensity((float)std::max(0.0, std::min(1.0, *laser)));
        } catch (const std::exception& ex) { e = ex.what(); return false; }
        return true;
    });
    ctrl.setBackend([&](const std::string& mode, std::string& e) -> bool {
        return buildPipe(mode, e);
    });
    ctrl.setDisparity([&](bool autoNorm, float frac, std::string& e) -> bool {
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p) { e = "device not ready"; return false; }
        p->setNormalization(autoNorm, frac);  // live, no rebuild
        return true;
    });
    ctrl.setExtended([&](bool enabled, std::string& e) -> bool {
        g_extended = enabled;
        std::shared_ptr<DepthPipeline> p;
        std::string b;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; b = pipe ? pipe->backend() : "stereo"; }
        if (b == "sgbm") {
            // Host SGBM: swap the StereoSGM range live (no device reopen / rebuild).
            if (!p) { e = "device not ready"; return false; }
            p->setSgbmExtended(enabled);
            return true;
        }
        // Stereo: swap via the runtime StereoDepthConfig (live, no device reopen --
        // a rebuild costs a 30-60s PoE device reopen and used to break the stream).
        if (p && p->setStereoExtended(enabled)) return true;
        return buildPipe(b, e);  // fallback (e.g. no pipeline yet)
    });
    ctrl.setShutdown([&]() { g_run = false; });
    ctrl.start(8080);

    std::cout << "DEPTH server streaming (backend=" << backend << ") over RTSP. Control on :8080.\n";

    cv::cuda::GpuMat nv12;
    std::vector<uint8_t> nalus;
    const auto t0 = std::chrono::steady_clock::now();
    auto lastIdr = t0;

    while (g_run) {
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        bool got = false;
        try {
            got = p->nextFrameNV12(nv12);
        } catch (const std::exception& e) {
            std::cerr << "frame error: " << e.what() << "\n";
        }
        // Release the pipeline ref BEFORE the (possibly blocking) RTSP write.
        p.reset();
        if (!got) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        auto now = std::chrono::steady_clock::now();
        int64_t tsUs = std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count();
        bool idr = forceIdr.exchange(false) || rtspDepth.consumeRespawned();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - lastIdr).count() >= 1) idr = true;
        if (idr) lastIdr = now;
        if (encoder.encode(nv12, idr, tsUs, nalus) && !nalus.empty()) rtspDepth.write(nalus);
    }

    std::cout << "DEPTH server shutting down...\n";
    rtspDepth.stop();
    ctrl.stop();
    { std::lock_guard<std::mutex> lk(pipeMtx); pipe.reset(); }
    encoder.destroy();
    cuDevicePrimaryCtxRelease(dev);
    return 0;
}
