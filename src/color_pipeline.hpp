#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <depthai/depthai.hpp>

// Owns the OAK color pipeline (CAM_A) and ENCODES H.264 ON-DEVICE (RVC4 hardware
// encoder), yielding compressed access units. This is the RGB server, run
// NON-SIMULTANEOUSLY with the depth server.
//
// On-device encoding is what makes high fps work over the gigabit PoE link: raw
// NV12 at 1080p@60 is ~186 MB/s (over the wire budget), but the encoded H.264 is
// a few MB/s, so the sensor's high frame rates fit. It also sidesteps host NVENC
// and the NV12 plane-padding handling entirely.
class ColorPipeline {
public:
    ColorPipeline() = default;
    ~ColorPipeline() { stop(); }

    bool start(int w, int h, int fps);
    void stop();

    // Blocks (1s timeout) for the next on-device-encoded H.264 access unit
    // (Annex-B) and fills `out`. Returns false on timeout/error.
    bool nextEncoded(std::vector<uint8_t>& out);

    std::shared_ptr<dai::Device> device() const { return device_; }
    int width()  const { return w_; }
    int height() const { return h_; }
    int fps()    const { return fps_; }
    bool running() const { return pipeline_ && pipeline_->isRunning(); }

private:
    int w_ = 1280, h_ = 720, fps_ = 30;
    std::shared_ptr<dai::Pipeline> pipeline_;
    std::shared_ptr<dai::Device> device_;
    std::shared_ptr<dai::MessageQueue> queue_;
};
