#include "nvenc_encoder.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>

#include <windows.h>
#include <nvEncodeAPI.h>

namespace {
NV_ENCODE_API_FUNCTION_LIST* FL(void* p) {
    return reinterpret_cast<NV_ENCODE_API_FUNCTION_LIST*>(p);
}

struct CtxGuard {
    explicit CtxGuard(CUcontext c) { cuCtxPushCurrent(c); }
    ~CtxGuard() { CUcontext old; cuCtxPopCurrent(&old); }
};

#define NVENC_OK(call)                                                       \
    do {                                                                    \
        NVENCSTATUS _s = (call);                                            \
        if (_s != NV_ENC_SUCCESS) {                                         \
            std::cerr << "NVENC error " << _s << " at " #call "\n";        \
            return false;                                                   \
        }                                                                   \
    } while (0)
}  // namespace

bool NvEncoder::init(CUcontext ctx, int width, int height, int fps, int bitrateKbps) {
    ctx_ = ctx; w_ = width; h_ = height; fps_ = fps;
    CtxGuard g(ctx_);

    HMODULE lib = LoadLibraryA("nvEncodeAPI64.dll");
    if (!lib) { std::cerr << "Cannot load nvEncodeAPI64.dll\n"; return false; }
    using CreateInstance_t = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
    auto createInstance =
        (CreateInstance_t)GetProcAddress(lib, "NvEncodeAPICreateInstance");
    if (!createInstance) { std::cerr << "No NvEncodeAPICreateInstance\n"; return false; }

    auto* fl = new NV_ENCODE_API_FUNCTION_LIST{};
    fl->version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENC_OK(createInstance(fl));
    fnListRaw_ = fl;

    // Open a CUDA encode session.
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp{};
    sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    sp.device = (void*)ctx_;
    sp.apiVersion = NVENCAPI_VERSION;
    NVENC_OK(fl->nvEncOpenEncodeSessionEx(&sp, &enc_));

    // Preset config for ultra-low-latency H.264.
    NV_ENC_PRESET_CONFIG pc{};
    pc.version = NV_ENC_PRESET_CONFIG_VER;
    pc.presetCfg.version = NV_ENC_CONFIG_VER;
    NVENC_OK(fl->nvEncGetEncodePresetConfigEx(
        enc_, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P3_GUID,
        NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY, &pc));

    NV_ENC_CONFIG cfg = pc.presetCfg;
    cfg.gopLength = NVENC_INFINITE_GOPLENGTH;        // IDR only on demand
    cfg.frameIntervalP = 1;                          // no B-frames
    cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    cfg.rcParams.averageBitRate = (uint32_t)bitrateKbps * 1000;
    cfg.rcParams.maxBitRate = (uint32_t)bitrateKbps * 1000;
    cfg.encodeCodecConfig.h264Config.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
    cfg.encodeCodecConfig.h264Config.sliceMode = 0;
    cfg.encodeCodecConfig.h264Config.sliceModeData = 0;

    NV_ENC_INITIALIZE_PARAMS ip{};
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = NV_ENC_CODEC_H264_GUID;
    ip.presetGUID = NV_ENC_PRESET_P3_GUID;
    ip.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    ip.encodeWidth = w_;  ip.encodeHeight = h_;
    ip.darWidth = w_;     ip.darHeight = h_;
    ip.maxEncodeWidth = w_; ip.maxEncodeHeight = h_;
    ip.frameRateNum = (uint32_t)fps_; ip.frameRateDen = 1;
    ip.enablePTD = 1;
    ip.encodeConfig = &cfg;
    NVENC_OK(fl->nvEncInitializeEncoder(enc_, &ip));

    // Persistent NV12 input buffer (device, pitched).
    if (cuMemAllocPitch(&inputPtr_, &inputPitch_, (size_t)w_, (size_t)h_ * 3 / 2, 16)
        != CUDA_SUCCESS) {
        std::cerr << "cuMemAllocPitch failed\n"; return false;
    }
    NV_ENC_REGISTER_RESOURCE rr{};
    rr.version = NV_ENC_REGISTER_RESOURCE_VER;
    rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    rr.width = w_; rr.height = h_;
    rr.pitch = (uint32_t)inputPitch_;
    rr.resourceToRegister = (void*)inputPtr_;
    rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
    NVENC_OK(fl->nvEncRegisterResource(enc_, &rr));
    registered_ = rr.registeredResource;

    NV_ENC_CREATE_BITSTREAM_BUFFER bb{};
    bb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    NVENC_OK(fl->nvEncCreateBitstreamBuffer(enc_, &bb));
    bitstream_ = bb.bitstreamBuffer;

    std::cout << "NVENC initialized " << w_ << "x" << h_ << " @" << fps_ << "fps\n";
    return true;
}

bool NvEncoder::encode(const cv::cuda::GpuMat& nv12, bool forceIdr, int64_t tsMicros,
                       std::vector<uint8_t>& out) {
    if (!enc_) return false;
    auto* fl = FL(fnListRaw_);
    CtxGuard g(ctx_);

    // Copy the colorized NV12 GpuMat into our registered input buffer (D2D).
    CUDA_MEMCPY2D cp{};
    cp.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.srcDevice = (CUdeviceptr)nv12.cudaPtr();
    cp.srcPitch = nv12.step;
    cp.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    cp.dstDevice = inputPtr_;
    cp.dstPitch = inputPitch_;
    cp.WidthInBytes = (size_t)w_;
    cp.Height = (size_t)h_ * 3 / 2;
    if (cuMemcpy2D(&cp) != CUDA_SUCCESS) { std::cerr << "cuMemcpy2D failed\n"; return false; }

    NV_ENC_MAP_INPUT_RESOURCE mr{};
    mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    mr.registeredResource = registered_;
    NVENC_OK(fl->nvEncMapInputResource(enc_, &mr));

    NV_ENC_PIC_PARAMS pp{};
    pp.version = NV_ENC_PIC_PARAMS_VER;
    pp.inputWidth = w_; pp.inputHeight = h_;
    pp.inputPitch = (uint32_t)inputPitch_;
    pp.inputBuffer = mr.mappedResource;
    pp.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    pp.outputBitstream = bitstream_;
    pp.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pp.inputTimeStamp = (uint64_t)tsMicros;
    if (forceIdr)
        pp.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;

    NVENCSTATUS es = fl->nvEncEncodePicture(enc_, &pp);
    if (es != NV_ENC_SUCCESS && es != NV_ENC_ERR_NEED_MORE_INPUT) {
        std::cerr << "nvEncEncodePicture error " << es << "\n";
        fl->nvEncUnmapInputResource(enc_, mr.mappedResource);
        return false;
    }

    NV_ENC_LOCK_BITSTREAM lb{};
    lb.version = NV_ENC_LOCK_BITSTREAM_VER;
    lb.outputBitstream = bitstream_;
    NVENC_OK(fl->nvEncLockBitstream(enc_, &lb));
    const uint8_t* p = (const uint8_t*)lb.bitstreamBufferPtr;
    out.assign(p, p + lb.bitstreamSizeInBytes);
    fl->nvEncUnlockBitstream(enc_, bitstream_);
    fl->nvEncUnmapInputResource(enc_, mr.mappedResource);
    return true;
}

void NvEncoder::destroy() {
    if (!enc_) return;
    auto* fl = FL(fnListRaw_);
    CtxGuard g(ctx_);
    // Flush
    NV_ENC_PIC_PARAMS eos{};
    eos.version = NV_ENC_PIC_PARAMS_VER;
    eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    fl->nvEncEncodePicture(enc_, &eos);
    if (bitstream_) fl->nvEncDestroyBitstreamBuffer(enc_, bitstream_);
    if (registered_) fl->nvEncUnregisterResource(enc_, registered_);
    if (inputPtr_) cuMemFree(inputPtr_);
    fl->nvEncDestroyEncoder(enc_);
    delete fl;
    enc_ = nullptr; fnListRaw_ = nullptr; bitstream_ = nullptr;
    registered_ = nullptr; inputPtr_ = 0;
}
