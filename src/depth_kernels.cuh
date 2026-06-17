#pragma once
#include <cstdint>
#include <cuda.h>

// Host-callable wrappers around the depth pipeline's GPU primitives, replacing
// the cv::cuda::* calls so depth_server links no OpenCV-CUDA module. Everything
// here operates on raw pitched device memory (DevMat::ptr / ::step) on the
// current primary CUDA context. This header is included by depth_pipeline.cpp
// (compiled by the host compiler) so it must stay free of device code / NPP /
// OpenCV headers -- only plain declarations + cuda.h.

// Single-channel element type of the source buffer for the scale kernels.
enum class DType { U8 = 1, U16 = 2, S16 = 3, F32 = 4 };

// dst(8U) = saturate_cast<uchar>(src * alpha + beta), rounding half-to-even to
// match OpenCV's convertTo(..., CV_8U, alpha, beta). Covers every former
// GpuMat.convertTo() to 8U from an 8U/16U/16S/32F source.
void scaleToU8(CUdeviceptr dst, size_t dstStep,
               CUdeviceptr src, size_t srcStep, DType srcType,
               int width, int height, double alpha, double beta);

// sgbm float path fused into one pass: src is libSGM's uint16 disparity (x16
// subpixel fixed point). out(8U) = saturate_cast<uchar>((src / 16) * scale);
// pixels equal to the libSGM invalid sentinel are forced to 0 (no-match black),
// reproducing convertTo(/16) + threshold(TOZERO) + convertTo(*scale).
void sgmDispToU8(CUdeviceptr dst, size_t dstStep,
                 CUdeviceptr src16u, size_t srcStep,
                 int width, int height, double scale, uint16_t invalidVal);

// target(8U)[p] = 0 wherever ref[p] == 0. Fuses cv::cuda::compare(==0) +
// setTo(0, mask). refElemSize selects the ref type: 1 = 8U, 2 = 16U.
void zeroWhereRefIsZero(CUdeviceptr target8u, size_t tgtStep,
                        CUdeviceptr ref, size_t refStep, int refElemSize,
                        int width, int height);

// Pack a grayscale plane into NV12: Y = gray8 (H x W), UV = neutral 128
// (H/2 x W). nv12 must be (H + H/2) rows. cuMemcpy2D luma + cuMemsetD2D8 chroma.
void packNV12(CUdeviceptr nv12, size_t nvStep,
              CUdeviceptr gray8, size_t grayStep,
              int width, int height);

// Bilinear remap (NPP nppiRemap_8u_C1R, NPPI_INTER_LINEAR). mapx/mapy are the
// CV_32FC1 outputs of cv::initUndistortRectifyMap. dst/src are 8U.
void remapLinear8u(CUdeviceptr dst, size_t dstStep,
                   CUdeviceptr src, size_t srcStep,
                   CUdeviceptr mapx, size_t mapxStep,
                   CUdeviceptr mapy, size_t mapyStep,
                   int width, int height);

// 256-bin histogram of an 8U image over [0,256) (NPP nppiHistogramEven_8u_C1R),
// downloaded into hostOut[256]. Bin boundaries match cv::cuda::histEven(.,256,0,256)
// so the 2/98-percentile auto-norm (bin 0 = no-match, excluded by the caller) is
// unchanged. Returns false on an NPP/CUDA error.
bool histEven256(int hostOut[256],
                 CUdeviceptr src8u, size_t srcStep,
                 int width, int height);
