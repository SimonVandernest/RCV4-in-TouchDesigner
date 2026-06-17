#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <opencv2/core.hpp>

// Minimal pitched device-memory buffer that replaces cv::cuda::GpuMat for the
// depth pipeline, so depth_server depends only on the standard (CUDA-less)
// opencv_world4130.dll. Single-channel only; elemSize is bytes per element:
//   1 = 8U, 2 = 16U/16S, 4 = 32F.
// All transfers use the CUDA driver API on the current (primary) context, which
// main_depth.cpp makes current at startup -- same context the kernels, NPP and
// libSGM run on.
struct DevMat {
    CUdeviceptr ptr = 0;
    size_t step = 0;            // row pitch in bytes
    int rows = 0, cols = 0, elemSize = 0;

    DevMat() = default;
    ~DevMat() { release(); }
    DevMat(const DevMat&) = delete;
    DevMat& operator=(const DevMat&) = delete;

    bool empty() const { return ptr == 0; }
    size_t widthBytes() const { return (size_t)cols * (size_t)elemSize; }

    // (Re)allocate only when the shape/elemSize changes -- scratch buffers are
    // reused every frame, matching cv::cuda::GpuMat::create().
    void create(int rows, int cols, int elemSize);

    // Host -> device. hostStep is the source row stride in bytes.
    void upload(const void* host, size_t hostStep, int rows, int cols, int elemSize);
    // Convenience: upload a single-channel cv::Mat (imgToMat views / rectify maps).
    void upload(const cv::Mat& m);

    // Device -> host. hostStep is the destination row stride in bytes.
    void download(void* host, size_t hostStep) const;

    void release();
};
