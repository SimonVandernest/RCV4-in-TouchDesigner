#include "cuda_dev.hpp"

#include <stdexcept>

void DevMat::create(int r, int c, int es) {
    if (ptr && rows == r && cols == c && elemSize == es) return;  // reuse
    release();
    size_t pitch = 0;
    // ElementSizeBytes hint of 16 satisfies texture/coalescing alignment for all
    // of our element sizes (1/2/4) and matches NVENC's cuMemAllocPitch hint.
    if (cuMemAllocPitch(&ptr, &pitch, (size_t)c * (size_t)es, (size_t)r, 16) != CUDA_SUCCESS)
        throw std::runtime_error("DevMat: cuMemAllocPitch failed");
    step = pitch; rows = r; cols = c; elemSize = es;
}

void DevMat::upload(const void* host, size_t hostStep, int r, int c, int es) {
    create(r, c, es);
    CUDA_MEMCPY2D cp{};
    cp.srcMemoryType = CU_MEMORYTYPE_HOST;
    cp.srcHost = host;
    cp.srcPitch = hostStep;
    cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.dstDevice = ptr;
    cp.dstPitch = step;
    cp.WidthInBytes = (size_t)c * (size_t)es;
    cp.Height = (size_t)r;
    if (cuMemcpy2D(&cp) != CUDA_SUCCESS)
        throw std::runtime_error("DevMat: cuMemcpy2D H2D failed");
}

void DevMat::upload(const cv::Mat& m) {
    upload(m.data, m.step, m.rows, m.cols, (int)m.elemSize());
}

void DevMat::download(void* host, size_t hostStep) const {
    CUDA_MEMCPY2D cp{};
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcDevice = ptr;
    cp.srcPitch = step;
    cp.dstMemoryType = CU_MEMORYTYPE_HOST;
    cp.dstHost = host;
    cp.dstPitch = hostStep;
    cp.WidthInBytes = widthBytes();
    cp.Height = (size_t)rows;
    if (cuMemcpy2D(&cp) != CUDA_SUCCESS)
        throw std::runtime_error("DevMat: cuMemcpy2D D2H failed");
}

void DevMat::release() {
    if (ptr) cuMemFree(ptr);
    ptr = 0; step = 0; rows = cols = elemSize = 0;
}
