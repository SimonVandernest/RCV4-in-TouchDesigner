cmake_minimum_required(VERSION 3.20)
project(rtsp_streaming_cpp VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/EHsc /bigobj)
    add_definitions(-DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -DWIN32_LEAN_AND_MEAN -D_WIN32_WINNT=0x0A00)
endif()

# ---------------------------------------------------------------------------
# Dependencies
#
# Set these cache vars when configuring (see BUILD.md), e.g.:
#   -Ddepthai_DIR=third_party/depthai-core-win64/lib/cmake/depthai
#   -DOpenCV_DIR=third_party/opencv_cuda_4.10.0/x64/vc17/lib   (dir w/ OpenCVConfig.cmake)
# ---------------------------------------------------------------------------
# depthai prebuilt bundles its dependency configs (nlohmann_json, libnop, XLink,
# xtensor, ...) under <root>/lib/cmake and <root>/share/cmake; put the install
# root on CMAKE_PREFIX_PATH so find_dependency() inside depthaiConfig resolves them.
list(PREPEND CMAKE_PREFIX_PATH
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/depthai-core-win64/depthai-core-v3.6.1-win64)
find_package(depthai REQUIRED)
message(STATUS "Found depthai: ${depthai_DIR}")

find_package(OpenCV REQUIRED COMPONENTS core imgproc cudaimgproc cudawarping cudastereo)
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

# CUDA driver API (for NVENC context interop with OpenCV's primary context)
find_package(CUDAToolkit REQUIRED)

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

# Runtime DLLs (depthai + OpenCV + CUDA) must be beside the exes (build/Release).
