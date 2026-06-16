#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// Minimal HTTP control server (cpp-httplib) for the SRT streaming build:
//   POST /illumination {flood?,laser?} -> OAK IR flood/laser (TD panel)
//   POST /backend      {mode:"stereo"|"sgbm"|"pointcloud"} -> switch depth backend
//   POST /rgb          {enabled,width,height,fps} -> color stream alongside depth
//   POST /disparity    {auto,max_disparity} -> depth grayscale normalization (live)
//   POST /extended     {enabled} -> stereo extended disparity range (rebuild)
//   POST /pointcloud   {near?,far?,sparse?,unit?,target?,matrix?[16]} -> live pc config
//   GET  /intrinsics   -> CAM_A intrinsics + near/far JSON (TD GLSL unprojection)
//   GET  /pointcloud/frame -> binary PCD1 blob (header + float32 xyz)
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
    // Point cloud config (live): near/far normalization window (mm), sparse,
    // unit ("mm"|"m"), target coordinate system ("none"|"cama"|"camb"|"camc"),
    // custom row-major 4x4. outMatrix receives the server-composed final matrix
    // (custom * extrinsics * unit-scale) echoed to the client so TD's GLSL uses
    // the exact same transform.
    using PointCloudFn = std::function<bool(float nearMm, float farMm, bool sparse,
                                            const std::string& unit, const std::string& target,
                                            const std::array<float, 16>& custom,
                                            std::array<float, 16>& outMatrix, std::string& err)>;
    // Returns the intrinsics JSON body, or false (-> 409) when unavailable.
    using IntrinsicsFn = std::function<bool(std::string& json, std::string& err)>;
    // Fills the binary point-cloud blob for GET /pointcloud/frame.
    using PcFrameFn = std::function<bool(std::vector<uint8_t>& blob, std::string& err)>;
    using ShutdownFn = std::function<void()>;

    ControlServer();
    ~ControlServer();
    void setIllumination(IlluminationFn f) { illumFn_ = std::move(f); }
    void setBackend(BackendFn f) { backendFn_ = std::move(f); }
    void setRgb(RgbFn f) { rgbFn_ = std::move(f); }
    void setDisparity(DisparityFn f) { disparityFn_ = std::move(f); }
    void setExtended(ExtendedFn f) { extendedFn_ = std::move(f); }
    void setPointCloud(PointCloudFn f) { pointCloudFn_ = std::move(f); }
    void setIntrinsics(IntrinsicsFn f) { intrinsicsFn_ = std::move(f); }
    void setPcFrame(PcFrameFn f) { pcFrameFn_ = std::move(f); }
    void setShutdown(ShutdownFn f) { shutdownFn_ = std::move(f); }
    bool start(int port);
    void stop();

private:
    IlluminationFn illumFn_;
    BackendFn backendFn_;
    RgbFn rgbFn_;
    DisparityFn disparityFn_;
    ExtendedFn extendedFn_;
    PointCloudFn pointCloudFn_;
    IntrinsicsFn intrinsicsFn_;
    PcFrameFn pcFrameFn_;
    ShutdownFn shutdownFn_;
    std::unique_ptr<class HttpCtl> http_;
    std::thread th_;
};