#include "depth_pipeline.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <chrono>

#include <opencv2/calib3d.hpp>

#include "depth_kernels.cuh"

namespace {
// Speckle filter tunables (x16 subpixel disparity units). maxDiff 32 == 2 px
// tolerance within a blob; connected blobs smaller than maxSpeckleSize px are
// invalidated. Raise maxSpeckleSize to remove larger streaks; raise maxDiff to
// merge more into a blob before the size test.
constexpr int kSpeckleMaxSize = 200;
constexpr int kSpeckleMaxDiff = 32;

cv::Mat toMat3x3(const std::vector<std::vector<float>>& v) {
    cv::Mat m(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) m.at<double>(r, c) = v[r][c];
    return m;
}
cv::Mat toMatCol(const std::vector<float>& v) {
    cv::Mat m((int)v.size(), 1, CV_64F);
    for (int i = 0; i < (int)v.size(); ++i) m.at<double>(i, 0) = v[i];
    return m;
}
// Wrap a depthai ImgFrame's raw bytes in a cv::Mat WITHOUT calling depthai's
// getFrame()/getCvFrame(): those allocate a cv::Mat via depthai's own (different
// version) OpenCV, which we must not exchange across the DLL boundary. Here only
// raw bytes cross; the cv::Mat is constructed by our OpenCV. The returned Mat is
// a view valid only while `f` is alive (we upload immediately).
cv::Mat imgToMat(const std::shared_ptr<dai::ImgFrame>& f) {
    auto data = f->getData();
    int w = (int)f->getWidth();
    int h = (int)f->getHeight();
    int stride = (int)f->getStride();
    if (w <= 0 || h <= 0) return cv::Mat();
    if (stride <= 0) stride = w;
    int bpp = std::max(1, stride / w);                 // 1=GRAY8/RAW8, 2=RAW16
    int type = (bpp >= 2) ? CV_16UC1 : CV_8UC1;
    return cv::Mat(h, w, type, (void*)data.data(), (size_t)stride);
}
}  // namespace

bool DepthPipeline::start(const std::string& backend, bool extended) {
    backend_ = (backend == "sgbm") ? "sgbm"
             : (backend == "pointcloud") ? "pointcloud"
             : "stereo";
    stereoExtended_ = extended;  // stereo: live range (runtime config), seeded
    sgbmExtended_ = extended;    // sgbm: live range, seeded from the requested state
    maxDispRange_ = kNumDisparities;  // overwritten below per backend
    pipeline_ = std::make_shared<dai::Pipeline>();

    // Build the mono camera nodes + request outputs BEFORE start(); obtain the
    // device handle only AFTER start() -- calling getDefaultDevice() mid-build
    // silently zeroes streaming (verified the hard way). mono @60fps: depth runs
    // alone (RGB is a separate non-simultaneous server) so it has the full link.
    auto monoLeft  = pipeline_->create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_B);
    auto monoRight = pipeline_->create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_C);

    const std::pair<uint32_t, uint32_t> size{(uint32_t)width_, (uint32_t)height_};

    if (backend_ == "stereo") {
        // On-device hardware block matching: NV12 mono in, disparity out.
        auto leftOut  = monoLeft->requestOutput(size, dai::ImgFrame::Type::NV12,
                                                dai::ImgResizeMode::CROP, 60.0f);
        auto rightOut = monoRight->requestOutput(size, dai::ImgFrame::Type::NV12,
                                                 dai::ImgResizeMode::CROP, 60.0f);
        auto stereo = pipeline_->create<dai::node::StereoDepth>();
        leftOut->link(stereo->left);
        rightOut->link(stereo->right);
        stereo->setRectification(true);
        stereo->setLeftRightCheck(true);
        stereo->initialConfig->setExtendedDisparity(extended);  // 95 vs 190 range
        stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::KERNEL_7x7);
        // Absolute max disparity (accounts for extended + subpixel, which is ON by
        // default => 16-bit output). Used as the fixed normalization divisor so
        // brightness == disparity regardless of per-frame content. Capture BOTH
        // extended states so the runtime toggle can swap the divisor live.
        {
            dai::StereoDepthConfig probe(*stereo->initialConfig);
            probe.setExtendedDisparity(false);
            stereoRangeStd_ = probe.getMaxDisparity();
            probe.setExtendedDisparity(true);
            stereoRangeExt_ = probe.getMaxDisparity();
        }
        maxDispRange_ = extended ? stereoRangeExt_ : stereoRangeStd_;
        stereoCfgTemplate_ = stereo->initialConfig;
        // Runtime config channel: lets setStereoExtended() flip the range without
        // a pipeline rebuild (device reopen). Must be created before start().
        stereoCfgQueue_ = stereo->inputConfig.createInputQueue();
        dispQueue_ = stereo->disparity.createOutputQueue(1, false);
    } else if (backend_ == "pointcloud") {
        // On-device StereoDepth (same settings as "stereo"), metric DEPTH output
        // aligned to CAM_A color via the on-device ImageAlign (RVC4 path of the
        // depthai PointCloud example). Color is H.264-encoded on the device from
        // the SAME camera output that drives the alignment, so the two RTSP
        // streams are pixel-aligned -- TD colorizes points by index.
        auto leftOut  = monoLeft->requestOutput(size, dai::ImgFrame::Type::NV12,
                                                dai::ImgResizeMode::CROP, 60.0f);
        auto rightOut = monoRight->requestOutput(size, dai::ImgFrame::Type::NV12,
                                                 dai::ImgResizeMode::CROP, 60.0f);
        auto stereo = pipeline_->create<dai::node::StereoDepth>();
        leftOut->link(stereo->left);
        rightOut->link(stereo->right);
        stereo->setRectification(true);
        stereo->setLeftRightCheck(true);
        stereo->initialConfig->setExtendedDisparity(extended);
        stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::KERNEL_7x7);
        stereoCfgTemplate_ = stereo->initialConfig;
        stereoCfgQueue_ = stereo->inputConfig.createInputQueue();  // live extended toggle

        auto color = pipeline_->create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_A);
        auto colorOut = color->requestOutput(size, dai::ImgFrame::Type::NV12,
                                             dai::ImgResizeMode::CROP, 60.0f);

        auto align = pipeline_->create<dai::node::ImageAlign>();
        stereo->depth.link(align->input);
        colorOut->link(align->inputAlignTo);
        alignedQueue_ = align->outputAligned.createOutputQueue(1, false);

        auto enc = pipeline_->create<dai::node::VideoEncoder>();
        enc->setDefaultProfilePreset(60.0f, dai::VideoEncoderProperties::Profile::H264_MAIN);
        enc->setRateControlMode(dai::VideoEncoderProperties::RateControlMode::CBR);
        enc->setBitrateKbps(8000);
        enc->setNumBFrames(0);            // low latency, monotonic DTS for -c:v copy
        enc->setKeyframeFrequency(60);    // ~1 keyframe/sec for RTSP late-joiners
        colorOut->link(enc->input);       // colorOut fans out: align + encoder
        colorEncQueue_ = enc->out.createOutputQueue(8, false);
    } else {
        // Host GPU SGBM: pull rectified-on-host grayscale mono pairs.
        auto leftOut  = monoLeft->requestOutput(size, dai::ImgFrame::Type::GRAY8,
                                                dai::ImgResizeMode::CROP, 60.0f);
        auto rightOut = monoRight->requestOutput(size, dai::ImgFrame::Type::GRAY8,
                                                 dai::ImgResizeMode::CROP, 60.0f);
        leftQueue_  = leftOut->createOutputQueue(1, false);
        rightQueue_ = rightOut->createOutputQueue(1, false);

        // Default P1/P2 (10/120) measured best on this device (see webrtc-receiver memory).
        // numDisparities is the sgbm "max disparity" (128 standard / 256 extended);
        // both are libSGM-valid (multiples of 16, <=256). Can be swapped live in
        // nextFrameNV12 without a device reopen.
        buildSgm(extended ? kNumDisparitiesExt : kNumDisparities);
    }

    pipeline_->start();

    // The device handle is only safe to obtain AFTER start(). Used for stereo
    // calibration (sgbm rectify maps) and runtime IR illumination control.
    device_ = pipeline_->getDefaultDevice();
    if (backend_ == "sgbm") buildRectifyMaps();
    if (backend_ == "pointcloud") {
        // CAM_A intrinsics at the aligned-depth resolution: the unprojection basis
        // for both latestPointCloud() here and the GLSL reconstruction in TD.
        auto calib = device_->readCalibration();
        cv::Mat K = toMat3x3(calib.getCameraIntrinsics(dai::CameraBoardSocket::CAM_A,
                                                       width_, height_));
        pcFx_ = K.at<double>(0, 0);
        pcFy_ = K.at<double>(1, 1);
        pcCx_ = K.at<double>(0, 2);
        pcCy_ = K.at<double>(1, 2);
    }

    std::cout << "DepthPipeline started (backend=" << backend_ << ")\n";
    return true;
}

void DepthPipeline::stop() {
    try {
        if (pipeline_ && pipeline_->isRunning()) pipeline_->stop();
    } catch (...) {}
    pipeline_.reset();
    device_.reset();
    dispQueue_.reset();
    leftQueue_.reset();
    rightQueue_.reset();
    alignedQueue_.reset();
    colorEncQueue_.reset();
    stereoCfgQueue_.reset();
    stereoCfgTemplate_.reset();
    haveEma_ = false;
}

bool DepthPipeline::setStereoExtended(bool e) {
    // stereo AND pointcloud both run an on-device StereoDepth with a runtime
    // config channel; only sgbm takes the host-side path.
    if (backend_ == "sgbm" || !stereoCfgQueue_ || !stereoCfgTemplate_) return false;
    // Send a full config message (copy of the build-time config with the new
    // range) down the runtime inputConfig channel; the device applies it between
    // frames. The render thread swaps the normalization divisor via stereoExtended_.
    auto cfg = std::make_shared<dai::StereoDepthConfig>(*stereoCfgTemplate_);
    cfg->setExtendedDisparity(e);
    stereoCfgQueue_->send(cfg);
    stereoExtended_ = e;
    return true;
}

void DepthPipeline::buildRectifyMaps() {
    auto calib = device_->readCalibration();
    auto pairs = device_->getStereoPairs();
    if (pairs.empty()) throw std::runtime_error("No stereo pairs reported by device.");
    auto lcam = pairs[0].left;
    auto rcam = pairs[0].right;

    cv::Mat Ml = toMat3x3(calib.getCameraIntrinsics(lcam, width_, height_));
    cv::Mat Mr = toMat3x3(calib.getCameraIntrinsics(rcam, width_, height_));
    cv::Mat Dl = toMatCol(calib.getDistortionCoefficients(lcam));
    cv::Mat Dr = toMatCol(calib.getDistortionCoefficients(rcam));
    cv::Mat R  = toMat3x3(calib.getCameraRotationMatrix(lcam, rcam));
    cv::Mat T  = toMatCol(calib.getCameraTranslationVector(lcam, rcam));

    cv::Size sz(width_, height_);
    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(Ml, Dl, Mr, Dr, sz, R, T, R1, R2, P1, P2, Q,
                      cv::CALIB_ZERO_DISPARITY, 0);

    cv::Mat m1x, m1y, m2x, m2y;
    cv::initUndistortRectifyMap(Ml, Dl, R1, P1, sz, CV_32FC1, m1x, m1y);
    cv::initUndistortRectifyMap(Mr, Dr, R2, P2, sz, CV_32FC1, m2x, m2y);
    m1x_.upload(m1x); m1y_.upload(m1y);
    m2x_.upload(m2x); m2y_.upload(m2y);
}

void DepthPipeline::buildSgm(int disp) {
    // Allocate the rectified inputs (8U) + disparity output (16U) first so libSGM
    // is built with the actual device pitches (it takes pitch in ELEMENTS).
    gRectL_.create(height_, width_, 1);
    gRectR_.create(height_, width_, 1);
    gDisp16_.create(height_, width_, 2);
    // uniqueness 0.95 == OpenCV's "5" (% margin). subpixel ON => 16-bit output
    // scaled x16 (matches the old CV_16S x16 path).
    // Streak suppression: SCAN_8PATH (horizontal+vertical+oblique) instead of
    // SCAN_4PATH cancels single-direction cost bleed, and P2=480 (was 120) makes
    // the disparity jumps that form bright streaks expensive. P1 stays 10 (ratio
    // 48 -- strong; raise P1 to ~24 or drop P2 toward 240 if over-smoothed).
    sgm::StereoSGM::Parameters params(/*P1=*/10, /*P2=*/480, /*uniqueness=*/0.95f,
                                      /*subpixel=*/true, sgm::PathType::SCAN_8PATH);
    sgm_ = std::make_unique<sgm::StereoSGM>(
        width_, height_, disp, /*input_depth_bits=*/8, /*output_depth_bits=*/16,
        /*src_pitch=*/(int)gRectL_.step, /*dst_pitch=*/(int)(gDisp16_.step / 2),
        sgm::EXECUTE_INOUT_CUDA2CUDA, params);
    sgbmBuiltDisp_ = disp;
    maxDispRange_ = disp;
}

namespace {
// CUdeviceptr -> raw device pointer for libSGM's execute().
inline void* dptr(CUdeviceptr p) { return reinterpret_cast<void*>(static_cast<uintptr_t>(p)); }
}  // namespace

bool DepthPipeline::nextFrameNV12(DevMat& nv12Out) {
    if (backend_ == "pointcloud") {
        bool _to = false;
        auto df = alignedQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to);
        if (_to || !df) return false;
        cv::Mat dm = imgToMat(df);  // CV_16U metric depth (mm), 0 = invalid
        if (dm.empty() || dm.type() != CV_16UC1) return false;
        {
            // Cache for the on-demand raw tap (latestPointCloud). ~2MB memcpy.
            std::lock_guard<std::mutex> lk(pcMtx_);
            dm.copyTo(pcDepth_);
            ++pcSeq_;
        }
        gDepth16_.upload(dm);
        gDisp8_.create(gDepth16_.rows, gDepth16_.cols, 1);
        // v = 255*(far-z)/(far-near): z<=near saturates white, z>=far black
        // (saturate_cast clamps both ends), invalid (z==0) masked to black.
        const double nearMm = pcNear_.load(), farMm = pcFar_.load();
        const double a = -255.0 / (farMm - nearMm);
        scaleToU8(gDisp8_.ptr, gDisp8_.step, gDepth16_.ptr, gDepth16_.step, DType::U16,
                  gDepth16_.cols, gDepth16_.rows, a, 255.0 * farMm / (farMm - nearMm));
        zeroWhereRefIsZero(gDisp8_.ptr, gDisp8_.step, gDepth16_.ptr, gDepth16_.step,
                           /*refElemSize=*/2, gDepth16_.cols, gDepth16_.rows);
        packNV12(gDisp8_, nv12Out);  // metric window, no disparity stretch
        return true;
    }
    if (backend_ == "stereo") {
        bool _to = false;
        auto disp = dispQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to);
        if (_to || !disp) return false;
        cv::Mat dm = imgToMat(disp);  // CV_8U or CV_16U disparity
        gStereoIn_.upload(dm);
        gDisp8_.create(gStereoIn_.rows, gStereoIn_.cols, 1);
        // Fold the live extended state into the divisor (render thread only writes
        // maxDispRange_; the device applies the runtime config within a few frames,
        // so a brief divisor/range mismatch is at most a momentary brightness step).
        double want = stereoExtended_.load() ? stereoRangeExt_ : stereoRangeStd_;
        if (want != maxDispRange_) maxDispRange_ = want;
        // Fixed (non-adaptive) normalization: 255 == maxDispRange_ disparity, for
        // both 8-bit and 16-bit-subpixel disparity. Deterministic so the white-point
        // slider and extended toggle behave predictably (no per-frame auto-scaling
        // fighting the manual control). Handles 8-bit and 16-bit sources.
        const DType st = (dm.type() == CV_16UC1) ? DType::U16 : DType::U8;
        scaleToU8(gDisp8_.ptr, gDisp8_.step, gStereoIn_.ptr, gStereoIn_.step, st,
                  gStereoIn_.cols, gStereoIn_.rows, 255.0 / maxDispRange_, 0.0);
    } else {
        bool _to = false;
        auto lf = leftQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to);
        bool _to2 = false;
        auto rf = rightQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to2);
        if (_to || _to2 || !lf || !rf) return false;
        gUpL_.upload(imgToMat(lf));  // GRAY8 HxW
        gUpR_.upload(imgToMat(rf));
        // Live extended-range swap (control thread flips sgbmExtended_): recreate the
        // SGM with the new numDisparities + update the normalization divisor. Render
        // thread only -> no lock needed for sgm_/maxDispRange_.
        int wantDisp = sgbmExtended_.load() ? kNumDisparitiesExt : kNumDisparities;
        if (wantDisp != sgbmBuiltDisp_) buildSgm(wantDisp);
        remapLinear8u(gRectL_.ptr, gRectL_.step, gUpL_.ptr, gUpL_.step,
                      m1x_.ptr, m1x_.step, m1y_.ptr, m1y_.step, width_, height_);
        remapLinear8u(gRectR_.ptr, gRectR_.step, gUpR_.ptr, gUpR_.step,
                      m2x_.ptr, m2x_.step, m2y_.ptr, m2y_.step, width_, height_);
        // libSGM: uint16 disparity, x16 subpixel, invalid = get_invalid_disparity().
        sgm_->execute(dptr(gRectL_.ptr), dptr(gRectR_.ptr), dptr(gDisp16_.ptr));
        // Speckle removal: knock out small wrong-disparity blobs/streaks that pass
        // the LR check (libSGM has no speckle filter). Host round-trip on the x16
        // disparity -- 16U bit pattern == 16S, so we view it as CV_16S in place. The
        // invalid sentinel uint16 65520 == int16 -16, so newVal = get_invalid_disparity()
        // (-16) keeps the same sentinel that sgmDispToU8 already maps to black.
        hDisp16_.create(height_, width_, CV_16SC1);
        gDisp16_.download(hDisp16_.data, hDisp16_.step);
        cv::filterSpeckles(hDisp16_, /*newVal=*/sgm_->get_invalid_disparity(),
                           /*maxSpeckleSize=*/kSpeckleMaxSize,
                           /*maxDiff=*/kSpeckleMaxDiff, speckleBuf_);
        gDisp16_.upload(hDisp16_);
        gDisp8_.create(height_, width_, 1);
        // out = (disp16/16) * 255/maxDispRange_; invalid -> 0 (no-match black).
        sgmDispToU8(gDisp8_.ptr, gDisp8_.step, gDisp16_.ptr, gDisp16_.step,
                    width_, height_, 255.0 / maxDispRange_,
                    (uint16_t)sgm_->get_invalid_disparity());
    }
    stretchAndPackNV12(gDisp8_, nv12Out);
    return true;
}

void DepthPipeline::stretchAndPackNV12(const DevMat& disp8, DevMat& nv12Out) {
    const int W = disp8.cols, H = disp8.rows;
    gStretch_.create(H, W, 1);

    if (autoNorm_) {
        // Adaptive 2/98 percentile stretch over valid pixels via a 256-bin GPU
        // histogram; only the tiny histogram crosses to the host.
        int h[256] = {0};
        histEven256(h, disp8.ptr, disp8.step, W, H);  // bins [0,256)
        long long total = 0;
        for (int i = 1; i < 256; ++i) total += h[i];  // bin 0 = no-match, excluded

        double lo = 0, hi = 255;
        if (total > 0) {
            long long loCount = (long long)(0.02 * total);
            long long hiCount = (long long)(0.98 * total);
            long long acc = 0;
            lo = 1; hi = 255;
            for (int i = 1; i < 256; ++i) {
                acc += h[i];
                if (acc <= loCount) lo = i;
                if (acc <= hiCount) hi = i;
            }
            const double a = 0.1;  // EMA, anti-flicker (matches transform.py)
            if (!haveEma_) { loEma_ = lo; hiEma_ = hi; haveEma_ = true; }
            else { loEma_ = (1 - a) * loEma_ + a * lo; hiEma_ = (1 - a) * hiEma_ + a * hi; }
            lo = loEma_; hi = hiEma_;
            if (hi <= lo) hi = lo + 1.0;
        }

        // out = clamp((disp8 - lo) * 255/(hi-lo)) on the GPU.
        const double scale = 255.0 / (hi - lo);
        scaleToU8(gStretch_.ptr, gStretch_.step, disp8.ptr, disp8.step, DType::U8,
                  W, H, scale, -lo * scale);
    } else {
        // Manual white-point: disp8 is absolute (255 == maxDispRange_). The slider
        // frac in (0,1] sets where full white lands as a fraction of that range;
        // lower frac => brighter (near objects saturate sooner). saturate_cast clamps.
        const float frac = std::max(0.02f, std::min(1.0f, maxDispFrac_.load()));
        haveEma_ = false;  // drop stale EMA so re-enabling auto restarts cleanly
        scaleToU8(gStretch_.ptr, gStretch_.step, disp8.ptr, disp8.step, DType::U8,
                  W, H, 1.0 / frac, 0.0);
    }
    // Zero no-match pixels (disp8 == 0) in the stretched output.
    zeroWhereRefIsZero(gStretch_.ptr, gStretch_.step, disp8.ptr, disp8.step,
                       /*refElemSize=*/1, W, H);
    packNV12(gStretch_, nv12Out);
}

void DepthPipeline::packNV12(const DevMat& gray8, DevMat& nv12Out) {
    // Pack NV12: Y = gray, UV = neutral 128. Single buffer, rows = H*3/2.
    const int W = gray8.cols, H = gray8.rows;
    nv12Out.create(H + H / 2, W, 1);
    ::packNV12(nv12Out.ptr, nv12Out.step, gray8.ptr, gray8.step, W, H);
}

bool DepthPipeline::nextColorEncoded(std::vector<uint8_t>& out) {
    if (!colorEncQueue_) return false;
    bool to = false;
    auto f = colorEncQueue_->get<dai::EncodedFrame>(std::chrono::milliseconds(1000), to);
    if (to || !f) return false;
    auto data = f->getData();
    out.assign(data.begin(), data.end());
    return !out.empty();
}

namespace {
// Row-major 4x4 multiply: out = a * b.
std::array<float, 16> matMul4(const std::array<float, 16>& a, const std::array<float, 16>& b) {
    std::array<float, 16> o{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            float s = 0.f;
            for (int k = 0; k < 4; ++k) s += a[r * 4 + k] * b[k * 4 + c];
            o[r * 4 + c] = s;
        }
    return o;
}
constexpr std::array<float, 16> kIdentity4{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}  // namespace

bool DepthPipeline::setPointCloudConfig(bool sparse, const std::string& unit,
                                        const std::string& target,
                                        const std::array<float, 16>& custom,
                                        std::array<float, 16>& outMatrix, std::string& err) {
    if (backend_ != "pointcloud") { err = "backend is not pointcloud"; return false; }
    const float s = (unit == "m") ? 0.001f : 1.0f;  // depth is mm native

    // Target coordinate system: points are in the CAM_A frame (depth aligned to
    // color), so "none"/"cama" are identity; CAM_B/CAM_C come from calibration.
    std::array<float, 16> ext = kIdentity4;
    if (target == "camb" || target == "camc") {
        if (!device_) { err = "device not ready"; return false; }
        try {
            auto dst = (target == "camb") ? dai::CameraBoardSocket::CAM_B
                                          : dai::CameraBoardSocket::CAM_C;
            auto E = device_->readCalibration()
                         .getCameraExtrinsics(dai::CameraBoardSocket::CAM_A, dst);
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) ext[r * 4 + c] = E[r][c];
            // depthai calibration translation is in CENTIMETERS; the rotation acts on
            // unit-scaled points, so convert translation cm -> active unit (x10 to mm).
            ext[3] *= 10.f * s;
            ext[7] *= 10.f * s;
            ext[11] *= 10.f * s;
        } catch (const std::exception& e) {
            err = std::string("extrinsics: ") + e.what();
            return false;
        }
    } else if (!(target.empty() || target == "none" || target == "cama")) {
        err = "unknown target '" + target + "'";
        return false;
    }

    std::array<float, 16> scale = kIdentity4;
    scale[0] = scale[5] = scale[10] = s;

    outMatrix = matMul4(custom, matMul4(ext, scale));
    {
        std::lock_guard<std::mutex> lk(pcMtx_);
        pcSparse_ = sparse;
        pcMatrix_ = outMatrix;
    }
    return true;
}

bool DepthPipeline::latestPointCloud(std::vector<uint8_t>& blob, std::string& err) {
    cv::Mat d;
    bool sparse;
    std::array<float, 16> M;
    {
        std::lock_guard<std::mutex> lk(pcMtx_);
        if (pcDepth_.empty()) { err = "no depth frame yet"; return false; }
        pcDepth_.copyTo(d);
        sparse = pcSparse_;
        M = pcMatrix_;
    }
    const uint32_t W = (uint32_t)d.cols, H = (uint32_t)d.rows;
    const double fx = pcFx_, fy = pcFy_, cx = pcCx_, cy = pcCy_;
    if (fx <= 0 || fy <= 0) { err = "no intrinsics"; return false; }

    blob.clear();
    blob.resize(20 + (size_t)W * H * 12);
    auto put32 = [&](size_t off, uint32_t v) {
        blob[off] = (uint8_t)(v);
        blob[off + 1] = (uint8_t)(v >> 8);
        blob[off + 2] = (uint8_t)(v >> 16);
        blob[off + 3] = (uint8_t)(v >> 24);
    };
    put32(0, 0x31444350u);  // 'P','C','D','1' little-endian
    put32(4, W);
    put32(8, H);

    // Pinhole unprojection (identical math to dai::node::PointCloud) with the
    // composed matrix applied. Organized: every pixel, invalid = (0,0,0);
    // sparse: invalid pixels skipped.
    float* out = reinterpret_cast<float*>(blob.data() + 20);
    uint32_t n = 0;
    for (uint32_t v = 0; v < H; ++v) {
        const uint16_t* row = d.ptr<uint16_t>(v);
        for (uint32_t u = 0; u < W; ++u) {
            const uint16_t z16 = row[u];
            if (z16 == 0) {
                if (!sparse) {
                    out[n * 3] = out[n * 3 + 1] = out[n * 3 + 2] = 0.f;
                    ++n;
                }
                continue;
            }
            const float z = (float)z16;  // mm
            const float x = (float)((u - cx) * z / fx);
            const float y = (float)((v - cy) * z / fy);
            out[n * 3]     = M[0] * x + M[1] * y + M[2] * z + M[3];
            out[n * 3 + 1] = M[4] * x + M[5] * y + M[6] * z + M[7];
            out[n * 3 + 2] = M[8] * x + M[9] * y + M[10] * z + M[11];
            ++n;
        }
    }
    put32(12, n);
    put32(16, sparse ? 1u : 0u);
    blob.resize(20 + (size_t)n * 12);
    return true;
}

std::string DepthPipeline::intrinsicsJson() const {
    float nearMm = pcNear_.load(), farMm = pcFar_.load();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"fx\":%.4f,\"fy\":%.4f,\"cx\":%.4f,\"cy\":%.4f,"
                  "\"width\":%d,\"height\":%d,\"near\":%.1f,\"far\":%.1f,\"fps\":60}",
                  pcFx_, pcFy_, pcCx_, pcCy_, width_, height_, nearMm, farMm);
    return std::string(buf);
}
