#include "depth_kernels.cuh"

#include <cstdio>
#include <npp.h>

namespace {

// CUdeviceptr (an integer handle) -> typed device pointer.
template <typename T>
__host__ __device__ inline T devptr(CUdeviceptr p) {
    return reinterpret_cast<T>(static_cast<uintptr_t>(p));
}

constexpr int kTile = 16;
inline dim3 grid2d(int w, int h) {
    return dim3((w + kTile - 1) / kTile, (h + kTile - 1) / kTile);
}

// Match OpenCV saturate_cast<uchar>(double): round half-to-even, then clamp.
__device__ __forceinline__ unsigned char satU8(double v) {
    v = rint(v);
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return (unsigned char)v;
}

template <typename T>
__global__ void scaleKernel(unsigned char* dst, size_t dstStep,
                            const unsigned char* src, size_t srcStep,
                            int width, int height, double alpha, double beta) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const T* srow = reinterpret_cast<const T*>(src + (size_t)y * srcStep);
    unsigned char* drow = dst + (size_t)y * dstStep;
    drow[x] = satU8((double)srow[x] * alpha + beta);
}

__global__ void sgmDispKernel(unsigned char* dst, size_t dstStep,
                              const unsigned char* src, size_t srcStep,
                              int width, int height, double scale,
                              unsigned short invalidVal) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const unsigned short* srow =
        reinterpret_cast<const unsigned short*>(src + (size_t)y * srcStep);
    const unsigned short d = srow[x];
    const double v = (d == invalidVal) ? 0.0 : ((double)d / 16.0) * scale;
    dst[(size_t)y * dstStep + x] = satU8(v);
}

template <typename R>
__global__ void zeroKernel(unsigned char* tgt, size_t tgtStep,
                           const unsigned char* ref, size_t refStep,
                           int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const R* rrow = reinterpret_cast<const R*>(ref + (size_t)y * refStep);
    if (rrow[x] == (R)0) tgt[(size_t)y * tgtStep + x] = 0;
}

}  // namespace

void scaleToU8(CUdeviceptr dst, size_t dstStep,
               CUdeviceptr src, size_t srcStep, DType srcType,
               int width, int height, double alpha, double beta) {
    const dim3 block(kTile, kTile), g = grid2d(width, height);
    auto* d = devptr<unsigned char*>(dst);
    const auto* s = devptr<const unsigned char*>(src);
    switch (srcType) {
        case DType::U8:
            scaleKernel<unsigned char><<<g, block>>>(d, dstStep, s, srcStep, width, height, alpha, beta);
            break;
        case DType::U16:
            scaleKernel<unsigned short><<<g, block>>>(d, dstStep, s, srcStep, width, height, alpha, beta);
            break;
        case DType::S16:
            scaleKernel<short><<<g, block>>>(d, dstStep, s, srcStep, width, height, alpha, beta);
            break;
        case DType::F32:
            scaleKernel<float><<<g, block>>>(d, dstStep, s, srcStep, width, height, alpha, beta);
            break;
    }
}

void sgmDispToU8(CUdeviceptr dst, size_t dstStep,
                 CUdeviceptr src16u, size_t srcStep,
                 int width, int height, double scale, uint16_t invalidVal) {
    const dim3 block(kTile, kTile), g = grid2d(width, height);
    sgmDispKernel<<<g, block>>>(devptr<unsigned char*>(dst), dstStep,
                                devptr<const unsigned char*>(src16u), srcStep,
                                width, height, scale, invalidVal);
}

void zeroWhereRefIsZero(CUdeviceptr target8u, size_t tgtStep,
                        CUdeviceptr ref, size_t refStep, int refElemSize,
                        int width, int height) {
    const dim3 block(kTile, kTile), g = grid2d(width, height);
    auto* t = devptr<unsigned char*>(target8u);
    const auto* r = devptr<const unsigned char*>(ref);
    if (refElemSize == 2)
        zeroKernel<unsigned short><<<g, block>>>(t, tgtStep, r, refStep, width, height);
    else
        zeroKernel<unsigned char><<<g, block>>>(t, tgtStep, r, refStep, width, height);
}

void packNV12(CUdeviceptr nv12, size_t nvStep,
              CUdeviceptr gray8, size_t grayStep,
              int width, int height) {
    // Y plane (D2D copy).
    CUDA_MEMCPY2D cp{};
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcDevice = gray8;
    cp.srcPitch = grayStep;
    cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.dstDevice = nv12;
    cp.dstPitch = nvStep;
    cp.WidthInBytes = (size_t)width;
    cp.Height = (size_t)height;
    if (cuMemcpy2D(&cp) != CUDA_SUCCESS) { std::fprintf(stderr, "packNV12: luma copy failed\n"); return; }
    // UV plane = neutral 128 (H/2 rows).
    const CUdeviceptr uv = nv12 + (size_t)height * nvStep;
    cuMemsetD2D8(uv, nvStep, 128, (size_t)width, (size_t)(height / 2));
}

namespace {
// CUDA 13 removed the non-stream-context NPP entry points (the bare
// nppiRemap_8u_C1R / nppiHistogramEven_8u_C1R); only the *_Ctx forms remain, and
// nppGetStreamContext() is gone too. Build the context once from the current device
// (default stream 0). Render thread only.
const NppStreamContext& nppCtx() {
    static NppStreamContext ctx{};
    static bool init = false;
    if (!init) {
        ctx.hStream = 0;  // default stream
        cudaGetDevice(&ctx.nCudaDeviceId);
        cudaDeviceGetAttribute(&ctx.nMultiProcessorCount,
                               cudaDevAttrMultiProcessorCount, ctx.nCudaDeviceId);
        cudaDeviceGetAttribute(&ctx.nMaxThreadsPerMultiProcessor,
                               cudaDevAttrMaxThreadsPerMultiProcessor, ctx.nCudaDeviceId);
        cudaDeviceGetAttribute(&ctx.nMaxThreadsPerBlock,
                               cudaDevAttrMaxThreadsPerBlock, ctx.nCudaDeviceId);
        int shmem = 0;
        cudaDeviceGetAttribute(&shmem, cudaDevAttrMaxSharedMemoryPerBlock, ctx.nCudaDeviceId);
        ctx.nSharedMemPerBlock = (size_t)shmem;
        cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                               cudaDevAttrComputeCapabilityMajor, ctx.nCudaDeviceId);
        cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                               cudaDevAttrComputeCapabilityMinor, ctx.nCudaDeviceId);
        ctx.nStreamFlags = 0;
        init = true;
    }
    return ctx;
}
}  // namespace

void remapLinear8u(CUdeviceptr dst, size_t dstStep,
                   CUdeviceptr src, size_t srcStep,
                   CUdeviceptr mapx, size_t mapxStep,
                   CUdeviceptr mapy, size_t mapyStep,
                   int width, int height) {
    const NppiSize size{width, height};
    const NppiRect roi{0, 0, width, height};
    const NppStatus st = nppiRemap_8u_C1R_Ctx(
        devptr<const Npp8u*>(src), size, (int)srcStep, roi,
        devptr<const Npp32f*>(mapx), (int)mapxStep,
        devptr<const Npp32f*>(mapy), (int)mapyStep,
        devptr<Npp8u*>(dst), (int)dstStep, size, NPPI_INTER_LINEAR, nppCtx());
    if (st != NPP_SUCCESS) std::fprintf(stderr, "nppiRemap_8u_C1R error %d\n", (int)st);
}

bool histEven256(int hostOut[256],
                 CUdeviceptr src8u, size_t srcStep,
                 int width, int height) {
    // 257 boundaries [0,256] => 256 even bins, matching histEven(.,256,0,256).
    constexpr int kLevels = 257;
    const NppiSize roi{width, height};

    // Persistent device scratch + histogram buffer (render thread only; fixed
    // ROI in this app, but re-sized defensively if it ever grows).
    static CUdeviceptr sScratch = 0;
    static size_t sScratchBytes = 0;
    static CUdeviceptr sHist = 0;  // 256 ints on device

    size_t needBytes = 0;  // CUDA 13: NPP buffer-size param is size_t* (was int*)
    if (nppiHistogramEvenGetBufferSize_8u_C1R_Ctx(roi, kLevels, &needBytes, nppCtx()) != NPP_SUCCESS)
        return false;
    if (needBytes > sScratchBytes) {
        if (sScratch) cuMemFree(sScratch);
        if (cuMemAlloc(&sScratch, needBytes) != CUDA_SUCCESS) return false;
        sScratchBytes = needBytes;
    }
    if (!sHist && cuMemAlloc(&sHist, 256 * sizeof(Npp32s)) != CUDA_SUCCESS) return false;

    const NppStatus st = nppiHistogramEven_8u_C1R_Ctx(
        devptr<const Npp8u*>(src8u), (int)srcStep, roi,
        devptr<Npp32s*>(sHist), kLevels, /*nLowerLevel=*/0, /*nUpperLevel=*/256,
        devptr<Npp8u*>(sScratch), nppCtx());
    if (st != NPP_SUCCESS) { std::fprintf(stderr, "nppiHistogramEven error %d\n", (int)st); return false; }

    if (cuMemcpyDtoH(hostOut, sHist, 256 * sizeof(int)) != CUDA_SUCCESS) return false;
    return true;
}
