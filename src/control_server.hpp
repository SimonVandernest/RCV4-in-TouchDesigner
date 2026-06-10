#pragma once
#include <functional>
#include <memory>
#include <string>
#include <thread>

// Minimal HTTP control server (cpp-httplib) for the SRT streaming build:
//   POST /illumination {flood?,laser?} -> OAK IR flood/laser (TD panel)
//   POST /backend      {mode:"stereo"|"sgbm"} -> switch depth backend
//   POST /rgb          {enabled,width,height,fps} -> color stream alongside depth
//   POST /disparity    {auto,max_disparity} -> depth grayscale normalization (live)
//   POST /extended     {enabled} -> stereo extended disparity range (rebuild)
class ControlServer {
public:
    using IlluminationFn =
        std::function<bool(const double* flood, const double* laser, std::string& err)>;
    using BackendFn = std::function<bool(const std::string& mode, std::string& err)>;
    // width/height/fps are in/out: the callback may snap them to what the sensor
    // actually supports, and the snapped values are echoed back in the /rgb response.
    using RgbFn =
        std::function<bool(bool enabled, int& width, int& height, int& fps, std::string& err)>;
    // Live disparity->grayscale normalization. autoNorm=true => adaptive stretch;
    // false => fixed white-point at frac (0..1) of the absolute disparity range.
    using DisparityFn = std::function<bool(bool autoNorm, float frac, std::string& err)>;
    // Stereo extended disparity range toggle (95 <-> 190). Rebuilds the pipeline.
    using ExtendedFn = std::function<bool(bool enabled, std::string& err)>;
    using ShutdownFn = std::function<void()>;

    ControlServer();
    ~ControlServer();
    void setIllumination(IlluminationFn f) { illumFn_ = std::move(f); }
    void setBackend(BackendFn f) { backendFn_ = std::move(f); }
    void setRgb(RgbFn f) { rgbFn_ = std::move(f); }
    void setDisparity(DisparityFn f) { disparityFn_ = std::move(f); }
    void setExtended(ExtendedFn f) { extendedFn_ = std::move(f); }
    void setShutdown(ShutdownFn f) { shutdownFn_ = std::move(f); }
    bool start(int port);
    void stop();

private:
    IlluminationFn illumFn_;
    BackendFn backendFn_;
    RgbFn rgbFn_;
    DisparityFn disparityFn_;
    ExtendedFn extendedFn_;
    ShutdownFn shutdownFn_;
    std::unique_ptr<class HttpCtl> http_;
    std::thread th_;
};