OAK RTSP Server
===============

Low-latency RTSP streaming from a Luxonis OAK (DepthAI) camera, for consumption
in TouchDesigner or any RTSP client.

Two servers, run ONE AT A TIME (single OAK device):

  depth_server.exe [stereo|sgbm]   ->  rtsp://127.0.0.1:8554/live   (depth)
  rgb_server.exe   [w] [h] [fps]   ->  rtsp://127.0.0.1:8554/rgb    (color)

Both expose an HTTP control API on port 8080:
  POST /backend       {"mode":"stereo|sgbm"}        (depth backend switch)
  POST /illumination  {"flood":0..1,"laser":0..1}   (OAK IR flood/laser)
  POST /rgb           {"width":int,"height":int,"fps":int}   (rgb reconfigure)
  POST /shutdown      (clean device release)


REQUIREMENTS
------------
- Windows 10/11, 64-bit.
- A Luxonis OAK camera connected (PoE or USB).
- For the DEPTH server: an NVIDIA GPU with a recent driver (NVENC + CUDA 13).
  The CUDA runtime is bundled - no CUDA Toolkit install needed.
  The RGB server encodes on-device and does NOT require an NVIDIA GPU.


HOW TO RUN
----------
1. Start the RTSP relay first:
   Start Menu  ->  OAK RTSP Server  ->  "Start RTSP Relay (MediaMTX)"
   (Leave this window open while streaming. It listens on rtsp://127.0.0.1:8554.)

2. Start ONE server:
   Start Menu  ->  "Depth Server (stereo)"   or   "RGB Server"
   (Or run the .exe from the install folder with custom arguments.)

3. Open the stream in your client:
   - TouchDesigner: Video Stream In TOP, URL rtsp://127.0.0.1:8554/live (or /rgb)
   - VLC / ffplay:  ffplay rtsp://127.0.0.1:8554/live

   In TouchDesigner the controls panel normally launches the servers for you;
   point it at this install folder (its path is recorded in the registry under
   HKLM\Software\OAK RTSP Server\InstallDir).

Only one server may run at a time - the depth and color pipelines cannot share
the OAK device simultaneously. Use POST /shutdown (or close the window) before
switching.


LICENSING
---------
See LICENSE.txt for bundled third-party component licenses (ffmpeg, OpenCV,
DepthAI, MediaMTX). The bundled ffmpeg.exe is licensed under GPLv3; see
LICENSE.txt for the corresponding source offer.
