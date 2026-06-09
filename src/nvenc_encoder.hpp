#pragma once
#include <cstdint>
#include <vector>
#include <cuda.h>
#include <opencv2/core/cuda.hpp>

// Minimal NVENC H.264 encoder tuned for ultra-low latency, fed from a CUDA NV12
// GpuMat. Output is Annex-B (start-code separated) NAL units, which the
// libdatachannel H264RtpPacketizer parses with NalUnit::Separator::StartSequence.
//
// Low-latency config: ULTRA_LOW_LATENCY tuning, CBR, no B-frames
// (frameIntervalP=1), infinite GOP with IDR forced on demand (new client / PLI),
// repeated SPS/PPS on IDR so a late joiner can decode immediately.
class NvEncoder {
public:
    NvEncoder() = default;
    ~NvEncoder() { destroy(); }

    // ctx must be the CUDA context OpenCV uses (the device primary context), so
    // the GpuMat memory is valid for NVENC. fps used for rate control only.
    bool init(CUcontext ctx, int width, int height, int fps, int bitrateKbps = 8000);

    // Encode one NV12 frame (rows = H*3/2). forceIdr emits a keyframe.
    // tsMicros is the presentation timestamp in microseconds.
    bool encode(const cv::cuda::GpuMat& nv12, bool forceIdr, int64_t tsMicros,
                std::vector<uint8_t>& out);

    void destroy();

private:
    void* enc_ = nullptr;            // encoder session
    void* fnListRaw_ = nullptr;      // NV_ENCODE_API_FUNCTION_LIST* (opaque here)
    CUcontext ctx_ = nullptr;
    int w_ = 0, h_ = 0, fps_ = 30;

    CUdeviceptr inputPtr_ = 0;       // our persistent NV12 input buffer
    size_t inputPitch_ = 0;
    void* registered_ = nullptr;     // NV_ENC_REGISTERED_PTR
    void* bitstream_ = nullptr;      // NV_ENC_OUTPUT_PTR
};
