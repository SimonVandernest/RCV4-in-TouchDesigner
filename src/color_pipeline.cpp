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
    // Above 60fps the IMX586 only delivers through its HFR sensor configs
    // (1280x720 up to 480fps, 1920x1080 up to 240fps). Those modes are NOT reachable
    // by letting requestOutput auto-pick, and forcing an NV12 request blocks their
    // selection. The HFR path below mirrors Luxonis' HFR example.
    const bool hfr = fps_ > 60;
    pipeline_ = std::make_shared<dai::Pipeline>();

    // Build camera + request output BEFORE start(); device handle only AFTER start()
    // (calling getDefaultDevice() mid-build zeroes streaming).
    //
    // Do NOT pin sensorResolution/sensorFps on build(): the HFR config advertises a
    // fractional max (e.g. 240.18, 480.42 fps), so an exact sensorFps like 240.0 fails
    // to match and the sensor silently yields no frames. Let requestOutput's fps drive
    // sensor-mode selection (it tolerantly picks a config whose maxFps >= fps), exactly
    // as Luxonis' HFR example does.
    auto color = pipeline_->create<dai::node::Camera>()->build(dai::CameraBoardSocket::CAM_A);

    // HFR: let the camera pick its native HFR type (std::nullopt). <=60: keep the
    // proven explicit NV12 request.
    auto out = hfr
        ? color->requestOutput({(uint32_t)w_, (uint32_t)h_}, std::nullopt,
                               dai::ImgResizeMode::CROP, (float)fps_)
        : color->requestOutput({(uint32_t)w_, (uint32_t)h_}, dai::ImgFrame::Type::NV12,
                               dai::ImgResizeMode::CROP, (float)fps_);

    // On-device H.264 encoder (RVC4 hardware). The NV12 -> H.264 conversion stays
    // on the device, so only the compressed stream crosses the network.
    auto enc = pipeline_->create<dai::node::VideoEncoder>();
    enc->setDefaultProfilePreset((float)fps_, dai::VideoEncoderProperties::Profile::H264_MAIN);
    enc->setRateControlMode(dai::VideoEncoderProperties::RateControlMode::CBR);
    enc->setBitrateKbps(h264BitrateKbps(w_, h_));
    enc->setNumBFrames(0);             // no B-frames: low latency, monotonic DTS for -c:v copy
    enc->setKeyframeFrequency(fps_);   // ~1 keyframe/sec so RTSP late-joiners decode

    if (hfr) {
        // VideoEncoder has a documented limitation with native sensor resolutions at
        // HFR; the Luxonis HFR example works around it with an ImageManip that outputs
        // height+10. Without this interposed manip the encoder yields zero frames.
        // Wire it the example's way: link manip->out to the encoder INPUT, do NOT call
        // enc->build() (build() auto-configures from a camera source output and does
        // not set up correctly behind an ImageManip -> encoder produces nothing).
        auto manip = pipeline_->create<dai::node::ImageManip>();
        manip->initialConfig->setOutputSize((uint32_t)w_, (uint32_t)(h_ + 10));
        manip->setMaxOutputFrameSize((int)(w_ * (h_ + 10) * 1.6));
        out->link(manip->inputImage);
        manip->out.link(enc->input);
    } else {
        enc->build(*out);
    }
    queue_ = enc->out.createOutputQueue(8, false);
    // Separate fan-out tap for the first-frame probe, so detecting "frames flow" does
    // NOT consume the streaming queue's first access unit (the SPS/PPS/IDR ffmpeg needs).
    std::shared_ptr<dai::MessageQueue> probeQ;
    if (hfr) probeQ = enc->out.createOutputQueue(2, false);

    pipeline_->start();
    device_ = pipeline_->getDefaultDevice();

    if (hfr) {
        // First-frame probe (HFR only): an unsupported (resolution, fps) can BUILD
        // without throwing yet produce nothing (the OAK "silently zeroes streaming"
        // footgun). Block for the first encoded access unit on the SEPARATE probe queue;
        // if none arrives, fail so the caller's retry loop reports an honest error
        // instead of publishing a dead RTSP stream TouchDesigner can never open.
        bool to = false;
        auto first = probeQ->get<dai::EncodedFrame>(std::chrono::milliseconds(8000), to);
        if (to || !first)
            throw std::runtime_error("no frames at " + std::to_string(w_) + "x" +
                                     std::to_string(h_) + "@" + std::to_string(fps_) +
                                     " (unsupported HFR sensor mode?)");
    }

    std::cout << "ColorPipeline (on-device H264) " << w_ << "x" << h_ << "@" << fps_
              << (hfr ? " HFR " : " ") << h264BitrateKbps(w_, h_) << "kbps\n";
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
