"""End-to-end smoke test for the C++ WebRTC depth server.

Connects to the running server exactly like the TouchDesigner whep module does
(POST /offer JSON), receives the H.264 depth track, decodes frames via aiortc,
and verifies frames arrive. Also checks /illumination once the device is up.

Usage:  python webrtc_test_client.py [stereo|sgbm]
Exit code 0 = PASS (>=5 decoded frames + illumination 200).
"""
import asyncio
import sys

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "stereo"
HOST = "http://localhost:8080"


async def gather_complete(pc):
    if pc.iceGatheringState == "complete":
        return
    fut = asyncio.get_event_loop().create_future()

    @pc.on("icegatheringstatechange")
    def _():
        if pc.iceGatheringState == "complete" and not fut.done():
            fut.set_result(None)

    await asyncio.wait_for(fut, timeout=10)


async def main():
    pc = RTCPeerConnection()
    pc.addTransceiver("video", direction="recvonly")
    frames = []
    first = asyncio.Event()

    @pc.on("track")
    def on_track(track):
        async def reader():
            try:
                while len(frames) < 60:
                    f = await track.recv()
                    frames.append((f.width, f.height))
                    first.set()
            except Exception as e:
                print("reader stopped:", e)

        asyncio.ensure_future(reader())

    await pc.setLocalDescription(await pc.createOffer())
    await gather_complete(pc)

    async with aiohttp.ClientSession() as s:
        async with s.post(
            f"{HOST}/offer",
            json={
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "options": {"depth_backend": BACKEND},
            },
        ) as r:
            ans = await r.json()

    if "sdp" not in ans:
        print("FAIL: bad answer:", ans)
        await pc.close()
        return 2

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp=ans["sdp"], type=ans["type"])
    )

    try:
        await asyncio.wait_for(first.wait(), timeout=25)
    except asyncio.TimeoutError:
        pass
    await asyncio.sleep(3)  # let a few more frames accumulate

    n = len(frames)
    last = frames[-1] if frames else None
    print(f"backend={BACKEND}  decoded_frames={n}  last_size={last}")

    illum_ok = False
    try:
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{HOST}/illumination", json={"laser": 0.5}) as r:
                txt = await r.text()
                illum_ok = r.status == 200
                print(f"illumination -> HTTP {r.status} {txt}")
    except Exception as e:
        print("illumination error:", e)

    await pc.close()

    ok = n >= 5 and illum_ok
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
