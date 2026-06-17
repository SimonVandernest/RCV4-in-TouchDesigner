cmake_minimum_required(VERSION 3.20)
# CUDA enabled for depth_server's raw kernels (src/depth_kernels.cu); rgb_server
# stays pure C++.
project(rtsp_streaming_cpp VERSION 1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# Build for the box's installed GPU (override with -DCMAKE_CUDA_ARCHITECTURES=...).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

if(MSVC)
    # /EHsc /bigobj for C++ TUs. For CUDA (.cu) the SAME MSVC flags must be forwarded
    # to the host compiler via -Xcompiler -- nvcc treats a bare /EHsc as an input file
    # ("A single input file is required..."), which broke libSGM + depth_kernels.cu.
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/bigobj>
    )
    add_definitions(-DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DWIN32_LEAN_AND_MEAN -D_WIN32_WINNT=0x0A00)
endif()

# ---------------------------------------------------------------------------
# Dependencies
#
# Set these cache vars when configuring (see BUILD.md), e.g.:
#   -Ddepthai_DIR=third_party/depthai-core-win64/lib/cmake/depthai
#   -DOpenCV_DIR=third_party/opencv413-sdk/x64/vc16/lib        (dir w/ OpenCVConfig.cmake)
# ---------------------------------------------------------------------------
# depthai prebuilt bundles its dependency configs (nlohmann_json, libnop, XLink,
# xtensor, ...) under <root>/lib/cmake and <root>/share/cmake; put the install
# root on CMAKE_PREFIX_PATH so find_dependency() inside depthaiConfig resolves them.
list(PREPEND CMAKE_PREFIX_PATH
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/depthai-core-win64/depthai-core-v3.6.1-win64)
find_package(depthai REQUIRED)
message(STATUS "Found depthai: ${depthai_DIR}")

# Official OpenCV 4.13 SDK (no CUDA modules). depth_server's GPU work now runs on
# raw CUDA kernels + NPP + libSGM; only CPU OpenCV (cv::Mat, stereoRectify,
# initUndistortRectifyMap) is used, so just core + calib3d.
find_package(OpenCV REQUIRED COMPONENTS core calib3d)
message(STATUS "Found OpenCV ${OpenCV_VERSION}: ${OpenCV_DIR}")

# libdatachannel as a subproject (built once, cached).
# Use mbedTLS (vendored + installed under third_party/mbedtls-install) as the TLS
# backend, since the box has no OpenSSL dev libs. libdatachannel's FindMbedTLS
# locates it via CMAKE_PREFIX_PATH; it also drives the bundled libsrtp/libjuice.
list(PREPEND CMAKE_PREFIX_PATH ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mbedtls-install)
set(USE_MBEDTLS ON CACHE BOOL "" FORCE)
set(NO_EXAMPLES ON CACHE BOOL "" FORCE)
set(NO_TESTS ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/libdatachannel EXCLUDE_FROM_ALL)

# CUDA driver API (for NVENC context interop with OpenCV's primary context) +
# NPP (remap, histogram) used by depth_server's GPU pipeline.
find_package(CUDAToolkit REQUIRED)

# libSGM (the SGM engine OpenCV's cudastereo wraps) -- replaces cv::cuda::StereoSGM.
# Built without its OpenCV wrapper so it pulls in no OpenCV-CUDA. Static link.
# (BUILD_OPENCV_WRAPPER is libSGM's actual flag; ENABLE_OPENCV_WRAPPER set too in
# case a fork renamed it. Both default OFF, but be explicit.)
set(BUILD_OPENCV_WRAPPER OFF CACHE BOOL "" FORCE)
set(ENABLE_OPENCV_WRAPPER OFF CACHE BOOL "" FORCE)
set(ENABLE_SAMPLES OFF CACHE BOOL "" FORCE)
set(ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(ENABLE_ZED_DEMO OFF CACHE BOOL "" FORCE)
set(LIBSGM_SHARED OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/libSGM EXCLUDE_FROM_ALL)

# Header-only deps
set(NVCODEC_INCLUDE  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nv-codec-headers/include/ffnvcodec)
set(HTTPLIB_INCLUDE  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib)
# nlohmann/json ships inside libdatachannel's deps; reuse it.
set(JSON_INCLUDE     ${CMAKE_CURRENT_SOURCE_DIR}/third_party/libdatachannel/deps/json/include)

# Two separate servers, run NON-SIMULTANEOUSLY (single OAK device):
#   depth_server -> depth (stereo/sgbm) on /live, control /backend + /illumination
#   rgb_server   -> color (CAM_A) on /rgb,    control /rgb {width,height,fps}
add_executable(depth_server
    src/main_depth.cpp
    src/nvenc_encoder.cpp
    src/depth_pipeline.cpp
    src/cuda_dev.cpp
    src/depth_kernels.cu
    src/rtsp_output.cpp
    src/control_server.cpp
)
add_executable(rgb_server      # color is encoded ON-DEVICE; no host NVENC needed
    src/main_rgb.cpp
    src/color_pipeline.cpp
    src/rtsp_output.cpp
    src/control_server.cpp
)

foreach(TGT depth_server rgb_server)
    target_include_directories(${TGT} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${NVCODEC_INCLUDE}
        ${HTTPLIB_INCLUDE}
        ${JSON_INCLUDE}
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(${TGT} PRIVATE
        depthai::core
        ${OpenCV_LIBS}
        CUDA::cuda_driver
        CUDA::cudart
    )
endforeach()

# depth_server-only: libSGM + NPP (nppc core, nppig geometry=remap, nppist
# statistics=histogram). rgb_server uses none of these.
target_link_libraries(depth_server PRIVATE
    sgm
    CUDA::nppc
    CUDA::nppig
    CUDA::nppist
)
# CUDA device-linking always pulls the static-CRT cudadevrt.lib (/MT), which warns
# LNK4098 against our /MD CRT. The static symbols resolve fine against MSVCRT; drop
# LIBCMT so the (benign) conflict warning goes away.
if(MSVC)
    target_link_options(depth_server PRIVATE /NODEFAULTLIB:LIBCMT)
endif()

# Runtime DLLs (depthai + OpenCV + CUDA) must be beside the exes (build/Release).
