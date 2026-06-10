#pragma once
#include <atomic>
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

    bool start(const std::string& backend, bool extended = false);
    void stop();

    // Disparity-to-grayscale normalization control (live, no rebuild).
    // autoNorm=true  -> adaptive 2/98 percentile stretch (default).
    // autoNorm=false -> fixed white-point: disparity == frac*maxDispRange_ maps to
    //                   full white. frac in (0,1]; lower frac = brighter (near clip).
    void setNormalization(bool autoNorm, float frac) {
        autoNorm_ = autoNorm;
        maxDispFrac_ = frac;
    }

    // Extended disparity range. sgbm path is host-side, so this live setter just
    // flags a StereoSGM swap (128 <-> 256) that nextFrameNV12 applies on the render
    // thread -- no device reopen / pipeline rebuild.
    void setSgbmExtended(bool e) { sgbmExtended_ = e; }

    // Stereo extended-range swap (95 <-> 190) at RUNTIME via the StereoDepth node's
    // inputConfig queue -- no device reopen / pipeline rebuild (a rebuild costs a
    // 30-60s device reopen on the PoE OAK and used to break the stream). Returns
    // false if not running the stereo backend (caller falls back to a rebuild).
    bool setStereoExtended(bool e);

    // Blocks (1s timeout) for the next disparity frame and fills nv12Out
    // (CV_8U, rows = H*3/2). Returns false on timeout/error.
    bool nextFrameNV12(cv::cuda::GpuMat& nv12Out);

    std::shared_ptr<dai::Device> device() const { return device_; }
    int width()  const { return width_; }
    int height() const { return height_; }
    const std::string& backend() const { return backend_; }
    // Current EFFECTIVE extended state: both backends reflect their live swap
    // state. Used by main's buildPipe to decide if a rebuild is needed.
    bool extended() const {
        return (backend_ == "sgbm") ? sgbmExtended_.load() : stereoExtended_.load();
    }
    bool running() const { return pipeline_ && pipeline_->isRunning(); }

private:
    void buildRectifyMaps();
    // disp8: CV_8U HxW, brightness proportional to disparity, 0 = no match.
    void stretchAndPackNV12(const cv::cuda::GpuMat& disp8, cv::cuda::GpuMat& nv12Out);

    std::string backend_ = "stereo";
    int width_ = 1280, height_ = 800;
    static constexpr int kNumDisparities = 128;     // sgbm standard search range
    static constexpr int kNumDisparitiesExt = 256;  // sgbm extended search range

    // Absolute max disparity for the active config (stereo: getMaxDisparity(),
    // accounts for extended + subpixel; sgbm: the StereoSGM numDisparities).
    // 255 == this value. Read+written only on the render thread.
    double maxDispRange_ = kNumDisparities;

    // Live normalization control (see setNormalization()).
    std::atomic<bool> autoNorm_{true};
    std::atomic<float> maxDispFrac_{1.0f};

    // Live sgbm extended-range control. sgbmExtended_ is the desired state (set by
    // the control thread via setSgbmExtended); sgbmBuiltDisp_ is what sgm_ was last
    // built with (render thread only) -- nextFrameNV12 recreates sgm_ when they differ.
    std::atomic<bool> sgbmExtended_{false};
    int sgbmBuiltDisp_ = kNumDisparities;

    // Live stereo extended-range control. stereoExtended_ is the desired state (set
    // by the control thread via setStereoExtended, which also sends the runtime
    // StereoDepthConfig); the render thread folds it into maxDispRange_ each frame.
    // stereoRangeStd_/Ext_ are the absolute getMaxDisparity() values for both
    // states, captured at build time (account for subpixel bits).
    std::atomic<bool> stereoExtended_{false};
    double stereoRangeStd_ = 95, stereoRangeExt_ = 190;
    std::shared_ptr<dai::InputQueue> stereoCfgQueue_;
    std::shared_ptr<dai::StereoDepthConfig> stereoCfgTemplate_;  // node's initialConfig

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
