#pragma once
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <depthai/depthai.hpp>
#include <libsgm.h>
#include "cuda_dev.hpp"

// Owns the OAK depth pipeline (mono CAM_B/CAM_C @60fps) and produces, per call,
// an NV12 DevMat whose luma is the grayscale-stretched disparity (closer =
// brighter, no-match = black) ready for NVENC. Keeps everything on the GPU.
//
// DEPTH-ONLY: this is the depth server. The color stream lives in a separate
// server (ColorPipeline / rgb_server) run NON-SIMULTANEOUSLY -- so depth gets the
// whole device + the full PoE link (60fps, lowest latency, no contention).
//
// Three backends, selected at start():
//   "stereo"     -> on-device StereoDepth (OAK hardware block matching)
//   "sgbm"       -> host GPU SGBM: NPP undistort-rectify remap + libSGM StereoSGM
//   "pointcloud" -> on-device StereoDepth + ImageAlign (depth aligned to CAM_A
//                   color). Luma = metric depth normalized over a live [near,far]
//                   window (closer = brighter). The SAME pipeline also H.264-encodes
//                   the CAM_A color ON THE DEVICE (drain via nextColorEncoded) and
//                   caches the latest aligned depth16 host-side so latestPointCloud()
//                   can unproject an XYZ point cloud ON DEMAND. The dai PointCloud
//                   node is intentionally NOT used: its XYZ output would stream
//                   continuously over the PoE link at ~6x the depth16 bitrate
//                   (~3 Gbps at 1280x800) -- host unprojection from the aligned
//                   depth we already receive is mathematically identical.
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
    // (8U, rows = H*3/2). Returns false on timeout/error.
    bool nextFrameNV12(DevMat& nv12Out);

    // ---- pointcloud backend only ----

    // Live metric normalization window for the depth->grayscale RTSP stream
    // (mm; closer = brighter, z<near saturates white, z>far black, invalid black).
    void setPointCloudRange(float nearMm, float farMm) {
        if (farMm <= nearMm + 1.f) farMm = nearMm + 1.f;
        pcNear_ = nearMm;
        pcFar_ = farMm;
    }

    // Point cloud config (mirrors the depthai PointCloud example's showcase params):
    // sparse: drop invalid points (organized WxH grid otherwise);
    // unit:   "mm" | "m" (uniform scale composed into the matrix);
    // target: "none"|"cama"|"camb"|"camc" -- target coordinate system, composed from
    //         device calibration extrinsics (points are natively in CAM_A frame
    //         since depth is aligned to color);
    // custom: row-major user 4x4 applied last.
    // Final matrix M = custom * extrinsics(CAM_A->target) * scale(unit); written to
    // outMatrix (row-major) so the HTTP response can hand it to TouchDesigner's GLSL
    // reconstruction, keeping both paths identical. Live, no rebuild.
    bool setPointCloudConfig(bool sparse, const std::string& unit, const std::string& target,
                             const std::array<float, 16>& custom,
                             std::array<float, 16>& outMatrix, std::string& err);

    // Drains the on-device H.264 color stream (Annex-B AUs). 1s timeout.
    bool nextColorEncoded(std::vector<uint8_t>& out);

    // Builds a binary point-cloud blob from the latest cached aligned depth frame:
    // 20-byte LE header {u32 magic 'PCD1', u32 width, u32 height, u32 numPoints,
    // u32 flags (bit0 = sparse)} + float32 xyz per point (organized = row-major
    // grid, invalid = 0,0,0). Pinhole unprojection with the composed matrix applied.
    bool latestPointCloud(std::vector<uint8_t>& blob, std::string& err);

    // CAM_A intrinsics at the aligned-depth resolution + the live near/far window,
    // as JSON for GET /intrinsics (TD's GLSL unprojection uniforms).
    std::string intrinsicsJson() const;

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
    // (Re)create the libSGM matcher for `disp` disparities (128/256). Allocates
    // the rectified-input / disparity-output scratch first so libSGM gets the
    // real device pitches.
    void buildSgm(int disp);
    // disp8: 8U HxW, brightness proportional to disparity, 0 = no match.
    void stretchAndPackNV12(const DevMat& disp8, DevMat& nv12Out);
    // gray8 -> NV12 (luma = gray8, chroma neutral 128).
    void packNV12(const DevMat& gray8, DevMat& nv12Out);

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
    std::shared_ptr<dai::MessageQueue> dispQueue_;     // stereo backend
    std::shared_ptr<dai::MessageQueue> leftQueue_;     // sgbm backend
    std::shared_ptr<dai::MessageQueue> rightQueue_;    // sgbm backend
    std::shared_ptr<dai::MessageQueue> alignedQueue_;  // pointcloud: aligned depth16
    std::shared_ptr<dai::MessageQueue> colorEncQueue_; // pointcloud: device H.264 color

    // pointcloud backend state. near/far are atomics (control thread writes, render
    // thread reads). The latest aligned depth + composed matrix live under pcMtx_
    // (render thread caches each frame; HTTP threads snapshot for the raw tap).
    std::atomic<float> pcNear_{300.f}, pcFar_{4000.f};  // mm
    mutable std::mutex pcMtx_;
    cv::Mat pcDepth_;          // CV_16U latest aligned depth (host copy)
    uint32_t pcSeq_ = 0;
    bool pcSparse_ = false;
    std::array<float, 16> pcMatrix_{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double pcFx_ = 0, pcFy_ = 0, pcCx_ = 0, pcCy_ = 0;  // CAM_A @ width_ x height_
    DevMat gDepth16_;                                    // pc render scratch (16U)

    // SGBM GPU state
    std::unique_ptr<sgm::StereoSGM> sgm_;
    DevMat m1x_, m1y_, m2x_, m2y_;         // rectify maps on GPU (32F)
    cv::Mat hDisp16_;                      // host CV_16S copy of gDisp16_ for filterSpeckles
    cv::Mat speckleBuf_;                   // cv::filterSpeckles working buffer

    // Reusable GPU scratch
    DevMat gStereoIn_;                     // stereo backend disparity upload (8U/16U)
    DevMat gUpL_, gUpR_, gRectL_, gRectR_, gDisp16_, gDisp8_, gStretch_;

    // Temporal contrast stretch state
    bool haveEma_ = false;
    double loEma_ = 0.0, hiEma_ = 0.0;
};
