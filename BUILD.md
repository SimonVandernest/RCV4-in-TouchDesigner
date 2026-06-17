# rtsp-streaming-cpp — C++ low-latency depth streaming (NVENC + GPU SGBM, RTSP)

C++ rebuild of the Python `webrtc-streaming` server (aiortc + cv2.cuda) to cut
latency. Replaces software encoding with **NVENC** and runs the host stereo
**SGBM on the GPU** (libSGM + NPP + raw CUDA kernels — no OpenCV-CUDA), keeping
data on the GPU from depthai → SGBM → colorize → NVENC. Transport is **RTSP**:
the NVENC H.264 stream is pushed to a
local **MediaMTX** relay (`third_party/mediamtx`), which TouchDesigner reads at
`rtsp://127.0.0.1:8554/live`. A small HTTP control server (`:8080`) handles
backend switching + illumination. (The earlier WebRTC/libdatachannel signaling
path was dropped in favour of RTSP; `src/signaling_server.*` is unused leftover.)

## TWO servers, run NON-SIMULTANEOUSLY (single OAK device)
The OAK is a PoE device; running depth + color together saturates the gigabit link
(~1s latency) AND depthai will not start a camera added on a device reopen. So depth
and color are **separate executables, only one running at a time** (both on control
port `:8080`). The TD `controls` panel switches modes (auto-exclusive: it `/shutdown`s
the current server, waits for the device to release, then launches the other).

- **`depth_server.exe [stereo|sgbm] [rtspUrl]`** — depth (mono CAM_B/CAM_C @60fps) →
  `rtsp://127.0.0.1:8554/live`. Control `:8080`:
  - `POST /backend` `{"mode":"stereo|sgbm"}` → live depth-backend switch (no restart).
  - `POST /illumination` `{"flood":0..1,"laser":0..1}` → OAK IR flood/laser; 409 if no device.
  - `POST /shutdown` → clean device release.
- **`rgb_server.exe [width] [height] [fps] [rtspUrl]`** — color (CAM_A), **H.264
  encoded ON THE OAK** (RVC4 hardware `VideoEncoder` node, not host NVENC) →
  `rtsp://127.0.0.1:8554/rgb`. On-device encoding is what lets the sensor's high
  frame rates (e.g. 1080p@60+) fit the gigabit PoE link — raw NV12 at 1080p is
  ~186 MB/s (capped ~35fps on the wire), the encoded stream is a few Mbps. It also
  produces correct color with no host-side NV12 plane handling. No CUDA/NVENC used.
  Control `:8080`:
  - `POST /rgb` `{"width":int,"height":int,"fps":int}` → reconfigure (rebuild) the color
    stream at a new resolution/fps (`enabled` field accepted but ignored — the server
    running IS "enabled").
  - `POST /shutdown` → clean device release.

(`src/signaling_server.*` + `src/options.*` are unused leftovers; not compiled.)

## Prerequisites (one-time)
1. **VS 2026 (v18) "Desktop development with C++"** workload + **C++ CMake tools** (provides `cl.exe`, bundled `cmake`/`ninja`).
2. **CUDA Toolkit 13.2+** — required, NOT 12.x. VS 2026's STL (`cl 14.51`) hard-rejects
   older nvcc (`yvals_core.h: error STL1002: expected CUDA 13.2 or newer`), so nvcc 12.x
   cannot compile `src/depth_kernels.cu`/libSGM at all. nvcc 13.2 builds clean. NPP
   runtime DLLs are the `*_13` set (`npp{c,ig,ist}64_13.dll` + `cudart64_13.dll`). cudart
   is **statically** linked into the exe, but the NPP DLLs still pull `cudart64_13.dll`.
3. NVIDIA driver new enough for the CUDA 13 runtime, with NVENC (`nvEncodeAPI64.dll` in System32).

## Bundled dependencies (already fetched into `third_party/`)
- `depthai-core-win64/depthai-core-v3.6.1-win64/` — prebuilt depthai C++ (`lib/cmake/depthai`).
  **Must be v3.4.0+**: IMX586 HFR (1280×720@480, 1920×1080@240) — i.e. RGB above 60fps —
  was added in depthai-core v3.4.0; v3.0.0 silently produces no frames above 60.
- `opencv413-sdk/` — official OpenCV **4.13.0** SDK (headers + `x64/vc16/lib/opencv_world4130.lib`),
  extracted from `opencv-4.13.0-windows.exe` with 7-Zip (do not run the installer).
  No CUDA modules — only `core`/`calib3d` are used (CPU). This is the SAME 4.13 that
  `depthai-core.dll` v3.6.1 links, so a single `opencv_world4130.dll` covers both.
- `libSGM/` — the semi-global-matching CUDA library (the engine OpenCV's `cudastereo`
  wraps); built from source via `add_subdirectory` with `ENABLE_OPENCV_WRAPPER=OFF` and
  `LIBSGM_SHARED=OFF` (static), so it adds no OpenCV-CUDA dependency and no runtime DLL.
- `libdatachannel/` — built from source via `add_subdirectory` (bundles libjuice/usrsctp/libsrtp + nlohmann/json).
- `nv-codec-headers/` — NVENC API header (runtime DLL is in System32).
- `cpp-httplib/` — single-header HTTP server for the control API.

## Toolchain on this box
Built with **Visual Studio 2026 (v18)** — `cl 14.51`, bundled `cmake 4.2` — and
**CUDA 13.2** (`nvcc 13.2.51`). The prebuilt OpenCV/depthai libs are VS2022 (v143)
but MSVC keeps a stable ABI across 2015–2022 and VS 2026 continues it, so a
**Release** build links fine.

CUDA must be selected explicitly on the VS generator with `-T cuda=<full path>` (see
below). CUDA 13 installs its MSBuild integration under VS2026's `v180`
BuildCustomizations; a bare `-T cuda=13.2` resolves to an empty `CudaToolkitDir` if
`CUDA_PATH_V13_2` isn't in the shell env, so pass the full toolkit path.

mbedTLS (TLS backend) is vendored: `third_party/mbedtls-3.6.2`, built/installed to
`third_party/mbedtls-install` (CMakeLists adds it to CMAKE_PREFIX_PATH and sets
`USE_MBEDTLS=ON`).

## Configure + build
```bat
cd oak-examples\streaming\rtsp-streaming-cpp
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 ^
  -T "cuda=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2" ^
  -Ddepthai_DIR=third_party/depthai-core-win64/depthai-core-v3.6.1-win64/lib/cmake/depthai ^
  -DOpenCV_DIR=third_party/opencv413-sdk/x64/vc16/lib ^
  -DCUDAToolkit_ROOT="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
cmake --build build --config Release
```

## Run
DLLs are colocated in `build/Release`, so run in place. Only ONE at a time:
```bat
build\Release\depth_server.exe stereo          REM depth -> rtsp://127.0.0.1:8554/live
build\Release\rgb_server.exe 1280 720 30       REM color -> rtsp://127.0.0.1:8554/rgb
```
Both push H.264 to MediaMTX; HTTP control on `:8080`.
TD normally launches these for you via the controls panel (mode toggle), which
(`/project1/illumination_control` → `server_ctrl.start()`); the depth stream is
consumed by `/project1/rtsp_receiver` (Connect).

## Status
First-draft port. The NVENC module is the most likely to need compile-time
fixes (verbose C API). Build iteratively; see comments in `src/`.

## Runtime DLLs (deployment)
The build copies nothing automatically; these are colocated in `build/Release/`
beside the exe (or put their dirs on PATH):
- `opencv_world4130.dll` — the ONLY OpenCV DLL now. **depthai-core.dll v3.6.1 was built
  against OpenCV 4.13**, so its DLL must be present to load or the exe fails with
  `0xC0000135 DLL_NOT_FOUND`; our code links the same 4.13 (CPU `core`/`calib3d` only),
  so one DLL covers both. We never exchange a cv::Mat across a DLL boundary — see
  `imgToMat` in depth_pipeline.cpp, which wraps depthai's raw getData(). Vendored at
  `third_party/opencv413-dll/` (DLL) / `third_party/opencv413-sdk/` (headers + .lib).
  (The old CUDA-enabled `opencv_world4100.dll` is gone: GPU work is now libSGM + NPP +
  raw kernels. depthai v3.0.0 used OpenCV 4.11 / `opencv_world4110.dll`.)
- `depthai-core.dll`, `dynamic_calibration.dll` (depthai bin) + `libusb-1.0.dll`
  (from libusb 1.0.27 VS2022/MS64 — depthai USB transport).
- libSGM and libdatachannel are statically linked — no runtime DLL for either.
- CUDA 13 runtime: NPP `npp{c,ig,ist}64_13.dll` (remap + histogram) + `cudart64_13.dll`
  (the NPP DLLs need it even though the exe static-links cudart). Found under the
  toolkit's `bin\x64\`. cuBLAS/cuFFT/cuDNN are no longer needed (they were only
  OpenCV-CUDA's deps).
- System: `nvcuda.dll`, `nvcuvid.dll`, `nvEncodeAPI64.dll` (driver).

## Run the tests (OAK must be connected)
> NOTE: `test\run_tests.ps1` is **stale** — it still references the old
> `webrtc_streaming_cpp.exe` + an SRT pull and predates the RTSP rearchitecture; it
> won't run as-is. Until it's rewritten, smoke-test manually: start
> `third_party\mediamtx\mediamtx.exe`, run `build\Release\depth_server.exe <backend>`,
> then pull frames with ffmpeg, e.g.
> `ffmpeg -rtsp_transport tcp -i rtsp://127.0.0.1:8554/live -frames:v 20 -f null -`
> (expect `Video: h264` and ~20 frames).

**Verified (CUDA 13 / opencv_world4130-only build, OAK connected):** all three
backends stream H.264 over RTSP — `stereo` and `sgbm` (libSGM) on `/live`, and
`pointcloud` on `/live` + `/rgb`. `dumpbin /dependents depth_server.exe` confirms it
imports `opencv_world4130.dll` (+ `nppig64_13`/`nppist64_13`) and **no
`opencv_world4100.dll`**. (The `:8080` control endpoints couldn't be exercised when a
local VLC web UI was squatting port 8080 — close it first.)

## Gotchas resolved (so this reproduces)
1. **mbedTLS needs `MBEDTLS_SSL_DTLS_SRTP`** (off by default) — enabled in
   `third_party/mbedtls-3.6.2/include/mbedtls/mbedtls_config.h` before build, else
   libdatachannel's dtlssrtptransport.cpp fails to compile.
2. **Point `OpenCV_DIR` at the SDK's lib dir** (the folder containing
   `OpenCVConfig.cmake`), i.e. `third_party/opencv413-sdk/x64/vc16/lib`. The official
   4.13 SDK is CUDA-free, so the old CUDA-version pinning workaround is no longer needed.
3. **libSGM CUDA arch**: the top-level `CMAKE_CUDA_ARCHITECTURES native` (settable via
   `-DCMAKE_CUDA_ARCHITECTURES=...`) flows into the libSGM subproject; if libSGM's own
   CMake forces an arch, pass the matching value.
4. depthai's prebuilt config resolves nlohmann_json/libnop/XLink/xtensor from its
   own install root — that root is on CMAKE_PREFIX_PATH.
5. **`/EHsc /bigobj` must be per-language**: applied to CUDA as bare flags, nvcc
   treats `/EHsc` as an input file (`A single input file is required...`). CMakeLists
   guards them with `$<COMPILE_LANGUAGE:CXX>` and forwards `-Xcompiler=/EHsc,/bigobj`
   for CUDA.
6. **CUDA 13 NPP is `_Ctx`-only**: the non-stream-context entry points
   (`nppiRemap_8u_C1R`, `nppiHistogramEven*`) and `nppGetStreamContext()` were removed;
   `depth_kernels.cu` uses the `*_Ctx` forms with a hand-built `NppStreamContext`, and
   `nppiHistogramEvenGetBufferSize` now takes `size_t*`.
7. **LNK4098 (LIBCMT vs MSVCRT)**: CUDA device-linking always pulls the static-CRT
   `cudadevrt.lib`; `depth_server` links `/NODEFAULTLIB:LIBCMT` to silence the (benign)
   conflict.
8. **opencv413-sdk include layout**: point at the dir whose `opencv2/` holds the real
   module headers (`core.hpp`, `calib3d.hpp`), not a shallow folder containing only
   `opencv.hpp` — extraction can double-nest `include/include/opencv2`.
