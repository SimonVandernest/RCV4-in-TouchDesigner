#pragma once
#include <memory>
#include <string>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudastereo.hpp>
#include <depthai/depthai.hpp>

// Owns the OAK depth pipeline (mono CAM_B/CAM_C @60fps) and produces, per call,
// an NV12 GpuMat whose luma is the grayscale-stretched disparity (closer =
// brighter, no-match = black) ready for NVENC. Keeps everything on the GPU.
//
// DEPTH-ONLY: this is the depth server. The color stream lives in a separate
// server (ColorPipeline / rgb_server) run NON-SIMULTANEOUSLY -- so depth gets the
// whole device + the full PoE link (60fps, lowest latency, no contention).
//
// Two backends, selected at start():
//   "stereo" -> on-device StereoDepth (OAK hardware block matching)
//   "sgbm"   -> host GPU SGBM: cuda undistort-rectify remap + cuda StereoSGM
class DepthPipeline {
public:
    DepthPipeline() = default;
    ~DepthPipeline() { stop(); }

    bool start(const std::string& backend);
    void stop();

    // Blocks (1s timeout) for the next disparity frame and fills nv12Out
    // (CV_8U, rows = H*3/2). Returns false on timeout/error.
    bool nextFrameNV12(cv::cuda::GpuMat& nv12Out);

    std::shared_ptr<dai::Device> device() const { return device_; }
    int width()  const { return width_; }
    int height() const { return height_; }
    const std::string& backend() const { return backend_; }
    bool running() const { return pipeline_ && pipeline_->isRunning(); }

private:
    void buildRectifyMaps();
    // disp8: CV_8U HxW, brightness proportional to disparity, 0 = no match.
    void stretchAndPackNV12(const cv::cuda::GpuMat& disp8, cv::cuda::GpuMat& nv12Out);

    std::string backend_ = "stereo";
    int width_ = 1280, height_ = 800;
    static constexpr int kNumDisparities = 128;

    std::shared_ptr<dai::Pipeline> pipeline_;
    std::shared_ptr<dai::Device> device_;

    // Output queues (size 1, non-blocking => latest frame only)
    std::shared_ptr<dai::MessageQueue> dispQueue_;   // stereo backend
    std::shared_ptr<dai::MessageQueue> leftQueue_;   // sgbm backend
    std::shared_ptr<dai::MessageQueue> rightQueue_;  // sgbm backend

    // SGBM GPU state
    cv::Ptr<cv::cuda::StereoSGM> sgm_;
    cv::cuda::GpuMat m1x_, m1y_, m2x_, m2y_;         // rectify maps on GPU

    // Reusable GPU scratch
    cv::cuda::GpuMat gUpL_, gUpR_, gRectL_, gRectR_, gDisp16_, gDispF_, gDisp8_;
    cv::cuda::GpuMat gStretch_, gMask_, gHist_;

    // Temporal contrast stretch state
    bool haveEma_ = false;
    double loEma_ = 0.0, hiEma_ = 0.0;
};
