#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Pipes NVENC H.264 (Annex-B) into a child ffmpeg that pushes RTSP to a local
// MediaMTX relay, which TouchDesigner's videostreamin TOP reads (server mode,
// hardware NVDEC). ffmpeg runs with -c:v copy (no re-encode) -> full hardware
// encode+decode path.
//
// MediaMTX drops the published path when ffmpeg exits, so write() self-respawns
// ffmpeg on a broken pipe -> survives TD connect/disconnect cycles.
class RtspOutput {
public:
    RtspOutput() = default;
    ~RtspOutput() { stop(); }
    bool start(const std::string& ffmpegExe, const std::string& rtspUrl, int fps);
    // Set the target without spawning ffmpeg now; the first write() spawns it
    // lazily. Used by the optional RGB stream, which only runs when enabled.
    void configure(const std::string& ffmpegExe, const std::string& rtspUrl, int fps);
    void write(const std::vector<uint8_t>& annexB);
    void stop();
    bool ok() const { return pipe_ != nullptr; }
    // True once after a (re)spawn, so the caller can force a keyframe.
    bool consumeRespawned() { bool r = respawned_; respawned_ = false; return r; }

private:
    bool spawn();
    FILE* pipe_ = nullptr;
    std::string ffmpegExe_, rtspUrl_;
    int fps_ = 30;
    bool respawned_ = false;
};
