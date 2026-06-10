#include "rtsp_output.hpp"
#include <iostream>

bool RtspOutput::spawn() {
    // Passthrough (-c:v copy) raw H264 in -> RTSP push to MediaMTX, low latency.
    // TIMESTAMPS: feed a fixed input framerate (-r fps) matching the REAL encoder
    // rate. ffmpeg then assigns monotonic PTS = frame/fps. We previously used
    // -use_wallclock_as_timestamps, but on the raw-h264 timebase that COLLIDES at
    // high fps (two frames -> same DTS: "non monotonic dts" -> stutter + latency).
    // A fixed rate only over-buffers if it is SLOWER than production -- here it
    // equals production (depth NVENC@60 = mono@60; rgb encoder fps), so no buildup.
    // Whole command wrapped in an extra pair of quotes for cmd.exe (_popen).
    std::string r = std::to_string(fps_ > 0 ? fps_ : 30);
    std::string cmd =
        "\"\"" + ffmpegExe_ + "\""
        " -loglevel warning -fflags nobuffer -flags low_delay"
        " -r " + r + " -f h264 -i pipe:0"
        " -c:v copy -f rtsp -rtsp_transport tcp -muxdelay 0 "
        "\"" + rtspUrl_ + "\"\"";
    pipe_ = _popen(cmd.c_str(), "wb");
    if (!pipe_) { std::cerr << "RtspOutput: failed to spawn ffmpeg\n"; return false; }
    respawned_ = true;
    std::cout << "RTSP output via ffmpeg -> " << rtspUrl_ << "\n";
    return true;
}

bool RtspOutput::start(const std::string& ffmpegExe, const std::string& rtspUrl, int fps) {
    ffmpegExe_ = ffmpegExe; rtspUrl_ = rtspUrl; fps_ = fps;
    return spawn();
}

void RtspOutput::configure(const std::string& ffmpegExe, const std::string& rtspUrl, int fps) {
    stop();  // drop any prior ffmpeg child; next write() respawns at the new target
    ffmpegExe_ = ffmpegExe; rtspUrl_ = rtspUrl; fps_ = fps;
}

void RtspOutput::write(const std::vector<uint8_t>& annexB) {
    if (annexB.empty()) return;
    auto now = std::chrono::steady_clock::now();
    if (pipe_ && lastWrite_.time_since_epoch().count() != 0 &&
        now - lastWrite_ > std::chrono::seconds(5)) {
        // Long frame gap: MediaMTX has likely dropped the idle publisher session
        // while ffmpeg sat blocked on stdin (alive but publishing nothing). Force
        // a fresh ffmpeg/session; the caller re-keys via consumeRespawned().
        std::cout << "RtspOutput: stale publisher after frame gap, respawning ffmpeg\n";
        _pclose(pipe_); pipe_ = nullptr;
    }
    if (!pipe_ && !spawn()) return;             // respawn after a client left
    size_t n = fwrite(annexB.data(), 1, annexB.size(), pipe_);
    if (n != annexB.size()) {
        // ffmpeg exited (caller disconnected). Reap and respawn on next frame.
        _pclose(pipe_); pipe_ = nullptr;
    } else {
        fflush(pipe_);
        lastWrite_ = now;
    }
}

void RtspOutput::stop() {
    if (pipe_) { _pclose(pipe_); pipe_ = nullptr; }
}
