#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include "cuda_dev.hpp"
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
// The "pointcloud" backend additionally publishes the device-encoded CAM_A color
// (pixel-aligned to the depth stream) to /rgb, exposes GET /intrinsics and an
// on-demand raw XYZ tap at GET /pointcloud/frame.
// Control on :8080: POST /backend {stereo|sgbm|pointcloud}, /illumination
// {flood,laser}, /disparity {auto,max_disparity} (live norm), /extended {enabled},
// /pointcloud {near,far,sparse,unit,target,matrix} (live), /shutdown.
// Args: [backend=stereo|sgbm|pointcloud] [rtspUrl]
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
    // Bind the CUDA runtime API (used by the depth kernels / NPP / libSGM) to the
    // same device-0 primary context we just made current.
    cudaSetDevice(0);

    NvEncoder encoder;
    if (!encoder.init(ctx, W, H, FPS)) { std::cerr << "NVENC init failed\n"; return 1; }

    std::mutex pipeMtx;
    std::shared_ptr<DepthPipeline> pipe;
    std::atomic<bool> forceIdr{true};
    std::atomic<bool> g_extended{false};  // desired stereo extended-disparity state

    // Desired point-cloud config. Lives HERE (not on DepthPipeline) so it survives
    // backend rebuilds; re-applied to a fresh pointcloud pipeline after buildPipe.
    struct PcCfg {
        float nearMm = 300.f, farMm = 4000.f;
        bool sparse = false;
        std::string unit = "mm", target = "none";
        std::array<float, 16> custom{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    };
    std::mutex pcCfgMtx;
    PcCfg pcCfg;
    auto applyPcCfg = [&](const std::shared_ptr<DepthPipeline>& p) {
        PcCfg c;
        { std::lock_guard<std::mutex> lk(pcCfgMtx); c = pcCfg; }
        p->setPointCloudRange(c.nearMm, c.farMm);
        std::array<float, 16> m;
        std::string e;
        if (!p->setPointCloudConfig(c.sparse, c.unit, c.target, c.custom, m, e))
            std::cerr << "pointcloud config apply failed: " << e << "\n";
    };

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
                if (b == "pointcloud") applyPcCfg(p);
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

    // Color stream for the pointcloud backend (device-encoded CAM_A, pixel-aligned
    // to the depth stream). configure() = lazy: ffmpeg only spawns on first write,
    // i.e. only while the pointcloud backend is actually producing color.
    RtspOutput rtspRgb;
    rtspRgb.configure(ffmpeg, "rtsp://127.0.0.1:8554/rgb", FPS);
    std::thread colorTh([&]() {
        std::vector<uint8_t> pkt;
        while (g_run) {
            std::shared_ptr<DepthPipeline> p;
            { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
            if (!p || p->backend() != "pointcloud") {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            bool got = false;
            try {
                got = p->nextColorEncoded(pkt);
            } catch (const std::exception& e) {
                std::cerr << "color frame error: " << e.what() << "\n";
            }
            p.reset();  // release before the (possibly blocking) RTSP write
            if (!got) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
            rtspRgb.write(pkt);  // OAK Annex-B H.264 -> ffmpeg -c:v copy -> RTSP
        }
    });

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
    ctrl.setPointCloud([&](float nearMm, float farMm, bool sparse, const std::string& unit,
                           const std::string& target, const std::array<float, 16>& custom,
                           std::array<float, 16>& outMatrix, std::string& e) -> bool {
        {
            // Always store: a fresh pointcloud pipeline re-applies via applyPcCfg,
            // so config sent while another backend runs isn't lost.
            std::lock_guard<std::mutex> lk(pcCfgMtx);
            pcCfg = {nearMm, farMm, sparse, unit, target, custom};
        }
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p || p->backend() != "pointcloud") { e = "backend is not pointcloud"; return false; }
        p->setPointCloudRange(nearMm, farMm);
        return p->setPointCloudConfig(sparse, unit, target, custom, outMatrix, e);
    });
    ctrl.setIntrinsics([&](std::string& body, std::string& e) -> bool {
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p || p->backend() != "pointcloud") { e = "backend is not pointcloud"; return false; }
        body = p->intrinsicsJson();
        return true;
    });
    ctrl.setPcFrame([&](std::vector<uint8_t>& blob, std::string& e) -> bool {
        std::shared_ptr<DepthPipeline> p;
        { std::lock_guard<std::mutex> lk(pipeMtx); p = pipe; }
        if (!p || p->backend() != "pointcloud") { e = "backend is not pointcloud"; return false; }
        return p->latestPointCloud(blob, e);
    });
    ctrl.setShutdown([&]() { g_run = false; });
    if (!ctrl.start(8080)) {
        std::cerr << "Control server failed to start on :8080 -- /shutdown and all "
                     "controls will be unavailable.\n";
        return 1;
    }

    std::cout << "DEPTH server streaming (backend=" << backend << ") over RTSP. Control on :8080.\n";

    DevMat nv12;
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
    if (colorTh.joinable()) colorTh.join();
    rtspDepth.stop();
    rtspRgb.stop();
    ctrl.stop();
    { std::lock_guard<std::mutex> lk(pipeMtx); pipe.reset(); }
    encoder.destroy();
    cuDevicePrimaryCtxRelease(dev);
    return 0;
}
