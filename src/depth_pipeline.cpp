#include "depth_pipeline.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <chrono>

#include <opencv2/calib3d.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/cudaimgproc.hpp>

namespace {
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

bool DepthPipeline::start(const std::string& backend) {
    backend_ = (backend == "sgbm") ? "sgbm" : "stereo";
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
        stereo->initialConfig->setMedianFilter(dai::StereoDepthConfig::MedianFilter::KERNEL_7x7);
        dispQueue_ = stereo->disparity.createOutputQueue(1, false);
    } else {
        // Host GPU SGBM: pull rectified-on-host grayscale mono pairs.
        auto leftOut  = monoLeft->requestOutput(size, dai::ImgFrame::Type::GRAY8,
                                                dai::ImgResizeMode::CROP, 60.0f);
        auto rightOut = monoRight->requestOutput(size, dai::ImgFrame::Type::GRAY8,
                                                 dai::ImgResizeMode::CROP, 60.0f);
        leftQueue_  = leftOut->createOutputQueue(1, false);
        rightQueue_ = rightOut->createOutputQueue(1, false);

        // Default P1/P2 (10/120) measured best on this device (see webrtc-receiver memory).
        sgm_ = cv::cuda::createStereoSGM(0, kNumDisparities, 10, 120, 5,
                                         cv::cuda::StereoSGM::MODE_HH4);
    }

    pipeline_->start();

    // The device handle is only safe to obtain AFTER start(). Used for stereo
    // calibration (sgbm rectify maps) and runtime IR illumination control.
    device_ = pipeline_->getDefaultDevice();
    if (backend_ == "sgbm") buildRectifyMaps();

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
    haveEma_ = false;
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

bool DepthPipeline::nextFrameNV12(cv::cuda::GpuMat& nv12Out) {
    if (backend_ == "stereo") {
        bool _to = false;
        auto disp = dispQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to);
        if (_to || !disp) return false;
        cv::Mat dm = imgToMat(disp);  // CV_8U or CV_16U disparity
        cv::cuda::GpuMat g;
        g.upload(dm);
        if (g.type() != CV_8U) {
            // Normalize 16-bit disparity to 8-bit by its current max.
            double mn, mx;
            cv::cuda::minMax(g, &mn, &mx);
            if (mx <= 0) mx = 1.0;
            g.convertTo(gDisp8_, CV_8U, 255.0 / mx);
        } else {
            gDisp8_ = g;  // already 8-bit, brightness ~ disparity
        }
    } else {
        bool _to = false;
        auto lf = leftQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to);
        bool _to2 = false;
        auto rf = rightQueue_->get<dai::ImgFrame>(std::chrono::milliseconds(1000), _to2);
        if (_to || _to2 || !lf || !rf) return false;
        gUpL_.upload(imgToMat(lf));  // GRAY8 HxW
        gUpR_.upload(imgToMat(rf));
        cv::cuda::remap(gUpL_, gRectL_, m1x_, m1y_, cv::INTER_LINEAR);
        cv::cuda::remap(gUpR_, gRectR_, m2x_, m2y_, cv::INTER_LINEAR);
        sgm_->compute(gRectL_, gRectR_, gDisp16_);            // CV_16S, x16, neg=invalid
        gDisp16_.convertTo(gDispF_, CV_32F, 1.0 / 16.0);      // float disparity
        cv::cuda::threshold(gDispF_, gDispF_, 0.0, 0.0, cv::THRESH_TOZERO);  // neg -> 0
        gDispF_.convertTo(gDisp8_, CV_8U, 255.0 / kNumDisparities);          // brightness ~ disp
    }
    stretchAndPackNV12(gDisp8_, nv12Out);
    return true;
}

void DepthPipeline::stretchAndPackNV12(const cv::cuda::GpuMat& disp8,
                                       cv::cuda::GpuMat& nv12Out) {
    const int W = disp8.cols, H = disp8.rows;

    // Percentile (2/98) over valid pixels via a 256-bin GPU histogram; only the
    // tiny histogram crosses to the host.
    cv::cuda::histEven(disp8, gHist_, 256, 0, 256);
    cv::Mat hist;
    gHist_.download(hist);  // 1x256 CV_32S
    const int* h = hist.ptr<int>(0);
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

    // out = clamp((disp8 - lo) * 255/(hi-lo)) on the GPU, then re-zero no-match.
    const double scale = 255.0 / (hi - lo);
    disp8.convertTo(gStretch_, CV_8U, scale, -lo * scale);
    cv::cuda::compare(disp8, 0, gMask_, cv::CMP_EQ);  // no-match mask
    gStretch_.setTo(cv::Scalar(0), gMask_);

    // Pack NV12: Y = stretched gray, UV = neutral 128. Single GpuMat, rows=H*3/2.
    if (nv12Out.rows != H + H / 2 || nv12Out.cols != W || nv12Out.type() != CV_8U)
        nv12Out.create(H + H / 2, W, CV_8U);
    gStretch_.copyTo(nv12Out.rowRange(0, H));
    nv12Out.rowRange(H, H + H / 2).setTo(cv::Scalar(128));
}
