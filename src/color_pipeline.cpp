#include "color_pipeline.hpp"

#include <chrono>
#include <iostream>

namespace {
int h264BitrateKbps(int w, int h) {
    long long px = (long long)w * h;
    if (px >= 3840LL * 2160) return 25000;  // 4K / full-sensor
    if (px >= 1920LL * 1080) return 12000;  // 1080p
    if (px >= 1280LL * 720)  return 8000;   // 720p
    return 5000;
}
}  // namespace

bool ColorPipeline::start(int w, int h, int fps) {
    w_ = w; h_ = h; fps_ = fps;
    pipeline_ = std::make_shared<dai::Pipeline>();

    // Build camera + request NV12 output BEFORE start(); device handle only AFTER
    // start() (calling getDefaultDevice() mid-build zeroes streaming).
    auto color = pipeline_->create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_A);
    auto out = color->requestOutput({(uint32_t)w_, (uint32_t)h_}, dai::ImgFrame::Type::NV12,
                                    dai::ImgResizeMode::CROP, (float)fps_);

    // On-device H.264 encoder (RVC4 hardware). The NV12 -> H.264 conversion stays
    // on the device, so only the compressed stream crosses the network.
    auto enc = pipeline_->create<dai::node::VideoEncoder>();
    enc->setDefaultProfilePreset((float)fps_, dai::VideoEncoderProperties::Profile::H264_MAIN);
    enc->setRateControlMode(dai::VideoEncoderProperties::RateControlMode::CBR);
    enc->setBitrateKbps(h264BitrateKbps(w_, h_));
    enc->setNumBFrames(0);             // no B-frames: low latency, monotonic DTS for -c:v copy
    enc->setKeyframeFrequency(fps_);   // ~1 keyframe/sec so RTSP late-joiners decode
    enc->build(*out);
    queue_ = enc->out.createOutputQueue(8, false);

    pipeline_->start();
    device_ = pipeline_->getDefaultDevice();
    std::cout << "ColorPipeline (on-device H264) " << w_ << "x" << h_ << "@" << fps_
              << " " << h264BitrateKbps(w_, h_) << "kbps\n";
    return true;
}

void ColorPipeline::stop() {
    try {
        if (pipeline_ && pipeline_->isRunning()) pipeline_->stop();
    } catch (...) {}
    pipeline_.reset();
    device_.reset();
    queue_.reset();
}

bool ColorPipeline::nextEncoded(std::vector<uint8_t>& out) {
    if (!queue_) return false;
    bool to = false;
    auto f = queue_->get<dai::EncodedFrame>(std::chrono::milliseconds(1000), to);
    if (to || !f) return false;
    auto data = f->getData();
    out.assign(data.begin(), data.end());
    return !out.empty();
}
