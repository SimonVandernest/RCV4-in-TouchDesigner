# rtsp-streaming-cpp — C++ low-latency depth streaming (NVENC + GPU SGBM, RTSP)

C++ rebuild of the Python `webrtc-streaming` server (aiortc + cv2.cuda) to cut
latency. Replaces software encoding with **NVENC** and runs the host stereo
**SGBM on the GPU** (OpenCV CUDA), keeping data on the GPU from depthai → SGBM →
colorize → NVENC. Transport is **RTSP**: the NVENC H.264 stream is pushed to a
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
1. **VS 2022 "Desktop development with C++"** workload + **C++ CMake tools** (provides `cl.exe`, `cmake`, `ninja`).
2. **CUDA Toolkit 12.1** (already installed) — its `bin` must be on `PATH` at runtime (provides `cudart64_12.dll`, NPP, cuBLAS, cuFFT for the OpenCV-CUDA DLLs).
3. NVIDIA driver with NVENC (`nvEncodeAPI64.dll` in System32 — already present).

## Bundled dependencies (already fetched into `third_party/`)
- `depthai-core-win64/depthai-core-v3.6.1-win64/` — prebuilt depthai C++ (`lib/cmake/depthai`).
  **Must be v3.4.0+**: IMX586 HFR (1280×720@480, 1920×1080@240) — i.e. RGB above 60fps —
  was added in depthai-core v3.4.0; v3.0.0 silently produces no frames above 60.
- `opencv_cuda_4.10.0/` — prebuilt OpenCV 4.10 `opencv_world` with CUDA (cudastereo, cudawarping). CUDA 12.5 build; runs on the 12.1 runtime (DLLs are major-versioned).
- `libdatachannel/` — built from source via `add_subdirectory` (bundles libjuice/usrsctp/libsrtp + nlohmann/json).
- `nv-codec-headers/` — NVENC API header (runtime DLL is in System32).
- `cpp-httplib/` — single-header HTTP server for the control API.

## Toolchain on this box
Built with **Visual Studio 2026 (v18)** — `cl 14.51`, bundled `cmake 4.2`. The
prebuilt OpenCV/depthai libs are VS2022 (v143) but MSVC keeps a stable ABI across
2015–2022 and VS 2026 continues it, so a **Release** build links fine. The VS
generator finds the toolset itself (no vcvars sourcing needed).

mbedTLS (TLS backend) is vendored: `third_party/mbedtls-3.6.2`, built/installed to
`third_party/mbedtls-install` (CMakeLists adds it to CMAKE_PREFIX_PATH and sets
`USE_MBEDTLS=ON`).

## Configure + build
```bat
cd oak-examples\streaming\rtsp-streaming-cpp
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 ^
  -Ddepthai_DIR=third_party/depthai-core-win64/depthai-core-v3.6.1-win64/lib/cmake/depthai ^
  -DOpenCV_DIR=third_party/opencv_cuda_4.10.0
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
- `opencv_world4100.dll` (CUDA build — our code) + `opencv_world4130.dll`
  (standard 4.13 — **depthai-core.dll v3.6.1 was built against OpenCV 4.13**, so its DLL
  must be present to load or the exe fails with `0xC0000135 DLL_NOT_FOUND`; we never
  exchange a cv::Mat across the two — see `imgToMat` in depth_pipeline.cpp, which wraps
  depthai's raw getData()). `opencv_world4130.dll` is vendored at
  `third_party/opencv413-dll/` — extract it from the official OpenCV 4.13.0 Windows
  release with 7-Zip (`7z e opencv-4.13.0-windows.exe -o<dir> opencv_world4130.dll -r`);
  do not run the installer. (depthai v3.0.0 used OpenCV 4.11 / `opencv_world4110.dll`.)
- `depthai-core.dll`, `dynamic_calibration.dll` (depthai bin) + `libusb-1.0.dll`
  (from libusb 1.0.27 VS2022/MS64 — depthai USB transport).
- `datachannel.dll` (libdatachannel; mbedTLS/libsrtp/libjuice/usrsctp are static in it).
- CUDA 12.1 runtime: `cudart64_12, cublas64_12, cublasLt64_12, cufft64_11,
  npp{c,ial,itc,ig,ist,idei,if,im,icc}64_12.dll` + `cudnn*64_9.dll`
  (cuDNN from the TouchDesigner_vEnv; opencv_world imports it though we never call dnn).
- System: `nvcuda.dll`, `nvcuvid.dll`, `nvEncodeAPI64.dll` (driver).

## Run the tests (OAK must be connected)
```bat
powershell -ExecutionPolicy Bypass -File test\run_tests.ps1
```
Boots the server, then `test\webrtc_test_client.py` (aiortc, in TouchDesigner_vEnv)
connects like the TD whep module, decodes the H.264 depth track, and checks
frames arrive + `/illumination` returns 200 — for both `stereo` and `sgbm`
backends. Exit 0 = all pass. Verified: 60 frames @1280x800 each backend.

## Gotchas resolved (so this reproduces)
1. **mbedTLS needs `MBEDTLS_SSL_DTLS_SRTP`** (off by default) — enabled in
   `third_party/mbedtls-3.6.2/include/mbedtls/mbedtls_config.h` before build, else
   libdatachannel's dtlssrtptransport.cpp fails to compile.
2. **OpenCV config pins CUDA exact 12.5.40** — relaxed `OpenCV_CUDA_VERSION` to
   `12.1.105` in the vendored `x64/vc17/lib/OpenCVConfig.cmake` (CUDA 12.x is
   minor-version ABI-compatible; DLLs are major-versioned).
3. **VS2026 toolset** isn't mapped by OpenCV's top-level pack config — point
   `OpenCV_DIR` directly at `.../opencv_cuda_4.10.0/x64/vc17/lib`.
4. depthai's prebuilt config resolves nlohmann_json/libnop/XLink/xtensor from its
   own install root — that root is on CMAKE_PREFIX_PATH.
