"""
A continuous camera through a real vision server, end to end: the client
makes it record, takes the photo before / after a moment, and the clip of
the last seconds (MP4 + one full photo). No camera and no bus: the camera
is a fake that draws the time into 12 MP photos; its own port, so it runs
beside the unit's server. About 20 s.

    python3 tools/verify/history_test.py
"""
import asyncio
import io
import os
import threading
import time
import traceback

import cv2
import numpy as np

from camera.history import Recording
from dorna_vision.server import app, pools
from dorna_vision_client import VisionClient, VisionServerError

PORT, SN = 4999, "fake"
FAILS = []


def ok(label, cond, info=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", label, info), flush=True)
    if not cond:
        FAILS.append(label)


class FakeCamera(Recording):
    """Its photo's brightness says when it was taken: one grey level per
    0.1 s of the current 20 s."""
    serial_number, state, msg = SN, "ok", ""
    base = cv2.resize(np.random.default_rng(0).integers(0, 60, (75, 100, 3), np.uint8), (4000, 3000))

    def connect(self, serial_number, **k):
        return True

    def get_all(self):
        t = time.time()
        img = self.base.copy()
        img[1000:2000, 1000:3000] = level(t)
        return (None,) * 5 + (img, None, None, t)

    def on_hardware_available(self, fn): pass
    def on_state_change(self, fn): pass
    def _set_state(self, *a): pass
    def recover(self): return True
    def close(self): self.record_stop()


def level(t):
    return 40 + int(t % 20 * 10)


def seen(img):
    h, w = img.shape[:2]
    return float(img[int(h * .4):int(h * .6), int(w * .3):int(w * .7)].mean())


pools.CAMERA_TYPES["fake"] = FakeCamera
POOL = {}
_init = pools.CameraPool.__init__
def init(self, **k):
    _init(self, mqtt_enabled=False)
    POOL["pool"] = self
pools.CameraPool.__init__ = init


def test():
    time.sleep(2)
    c = VisionClient(); c.connect(port=PORT)
    c.camera_add(SN, type="fake")
    cam = POOL["pool"].get(SN)
    ok("trigger: nothing is kept", cam.history is None)
    try:
        c.camera_photo(SN, before=time.time()); ok("trigger: camera_photo refused", False)
    except VisionServerError as ex:
        ok("trigger: camera_photo refused", "does not record" in str(ex), str(ex))

    c.camera_record(SN, history_s=2, fps=5)
    time.sleep(4.5)
    t = time.time()
    jpeg, m = c.camera_photo(SN, before=t, scale=0.5)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1)
    ok("before: taken just before", 0 <= t - m["t"] < 0.6, "%.2f s before, answered in %.2f s" % (t - m["t"], time.time() - t))
    ok("before: half size, the right photo", img.shape == (1500, 2000, 3) and m["size"] == [4000, 3000] and abs(seen(img) - level(m["t"])) < 3)
    t = time.time() + 0.5
    jpeg, m = c.camera_photo(SN, after=t, scale=0.25)
    ok("after: the first one after", 0 <= m["t"] - t < 0.6 and cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape[0] == 750, "%.2f s after" % (m["t"] - t))

    ts = [time.time()]
    while len(ts) < 6: ts.append(cam.history.newest(ts[-1]).t)
    ok("newest: never the same photo twice", all(b > a for a, b in zip(ts, ts[1:])))
    time.sleep(1); ok("newest: not behind after a pause", time.time() - cam.history.newest(ts[-1]).t < 0.6)

    # the live video (server/live.py), of a camera that makes none itself: every photo, at its own time
    import av, json as J, urllib.error, urllib.request
    from tornado.websocket import websocket_connect
    u = "http://127.0.0.1:%d/live/" % PORT
    with urllib.request.urlopen(u + SN + ".flv", timeout=10) as r:
        t, got = time.time(), []
        for f in av.open(r, format="flv").decode(video=0):
            got.append((float(f.pts * f.time_base), f.width, f.height))
            if len(got) == 8: break
    step = np.diff([g[0] for g in got])
    ok("live: the video is the photos, 5 a second", got[0][1:] == (2000, 1500) and 0.15 < np.mean(step) < 0.3, step)
    try:
        urllib.request.urlopen(u + "nobody.flv", timeout=5); ok("live: no such camera refused", False)
    except urllib.error.HTTPError as ex:
        ok("live: no such camera refused", ex.code == 404)

    async def watch():                              # as a page does, through go2rtc: the fallback's video
        ws = await websocket_connect("ws://127.0.0.1:%d/live/ws?camera=%s" % (PORT, SN))
        await ws.write_message(J.dumps({"type": "mse", "value": "avc1.640029,avc1.42001f"}))
        n = 0
        while n < 3:
            m = await asyncio.wait_for(ws.read_message(), 10)
            n += isinstance(m, bytes)
        ws.close(); return n
    ok("live: a page gets it from go2rtc", asyncio.run(watch()) == 3)

    # a watcher's look: what it says it looked at is the ROI it was given, in the camera's pixels
    c.detection_add("look", camera_serial_number=SN, detection={"cmd": "aruco"})
    two = [[[400, 400], [2000, 400], [2000, 1600], [400, 1600]], [[1600, 400], [3200, 400], [3200, 1600], [1600, 1600]]]
    _, jpeg, m = c.detection_photo("look", time.time(), roi={"corners": two, "crop": True}, img=True)
    ok("look: two plates that overlap, one outline", len(m["area"]) == 1 and jpeg and np.allclose(
        [np.min(m["area"][0], 0), np.max(m["area"][0], 0)], [[400, 400], [3200, 1600]], atol=8), m["area"])
    ok("look: no area is the whole photo", c.detection_photo("look", time.time())[2]["area"] == [])
    c.detection_remove("look")

    t = time.time(); t0 = time.perf_counter()
    mp4, full, m = c.camera_clip(SN, t - 2, t)
    took = time.perf_counter() - t0
    full_img = cv2.imdecode(np.frombuffer(full, np.uint8), 1)
    ok("clip: the full photo is the last one", full_img.shape == (3000, 4000, 3) and m["photo"]["t"] == m["frames"][-1]["t"] and t - m["photo"]["t"] < 0.6)
    import av
    with av.open(io.BytesIO(mp4)) as v:
        frames = [(float(f.pts * f.time_base), f.to_ndarray(format="bgr24")) for f in v.decode(video=0)]
    ok("clip: every photo is a frame", len(frames) == len(m["frames"]) >= 5, "%d frames, %.1f MB, %.1f s" % (len(frames), len(mp4) / 1e6, took))
    first = m["frames"][0]["t"]
    ok("clip: every frame at its own time", all(abs(p - (s["t"] - first)) < 0.003 for (p, _), s in zip(frames, m["frames"])))
    ok("clip: every frame is its photo", all(abs(seen(i) - level(s["t"])) < 4 for (_, i), s in zip(frames, m["frames"])))
    try:
        c.camera_photo(SN, before=t - 60); ok("too old: refused", False)
    except VisionServerError as ex:
        ok("too old: refused", True, str(ex))

    d = VisionClient(); d.connect(port=PORT)
    d.camera_add(SN, type="fake"); d.camera_record(SN, history_s=1, fps=2)
    c.close(); time.sleep(1.5)
    ok("a second client keeps it recording", cam.history is not None and cam.history.fps == 2)
    d.close(); time.sleep(2)
    ok("the last client gone: it stops", cam.history is None)
    print("FAILED: %s" % FAILS if FAILS else "ALL PASSED", flush=True)


def run():
    try:
        test()
    except Exception:
        traceback.print_exc()
        FAILS.append("crashed")
    os._exit(bool(FAILS))


threading.Thread(target=run, daemon=True).start()       # the server needs the main thread (signals)
asyncio.run(app.run_server(host="127.0.0.1", port=PORT, mqtt_enabled=False, webrtc_port=8557))
