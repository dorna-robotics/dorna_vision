"""
An open camera asked for with other settings, through a real vision
server: opened again when nobody else uses it, kept — and said so — when
somebody does. A fake camera, no bus, its own port. About 10 s.

    python3 tools/verify/pool_test.py
"""
import asyncio
import os
import threading
import time
import traceback

import numpy as np

from camera.history import Recording
from dorna_vision.server import app, pools
from dorna_vision_client import VisionClient

PORT, SN = 4998, "fake"
FAILS, OPENED, CLOSED, RECOVERED = [], [], [], []
PLUGGED = {"in": True}


def ok(label, cond, info=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", label, info), flush=True)
    if not cond:
        FAILS.append(label)


class FakeCamera(Recording):
    serial_number, state, msg, stream = SN, "ok", "", None

    def connect(self, serial_number, stream=None, **k):
        time.sleep(0.2)
        self.stream = stream
        OPENED.append(stream)
        return True

    def get_all(self):
        time.sleep(0.05)
        return (None,) * 5 + (np.zeros((60, 80, 3), np.uint8), None, None, time.time())

    def on_state_change(self, fn): pass
    def _set_state(self, *a): pass
    def recover(self):
        RECOVERED.append(PLUGGED["in"])
        self.state, self.msg = ("ok", "") if PLUGGED["in"] else ("down", "not on USB")
        return PLUGGED["in"]
    def close(self): self.record_stop(); CLOSED.append(self.stream)


pools.CAMERA_TYPES["fake"] = FakeCamera
POOL = {}
_init = pools.CameraPool.__init__
def init(self, **k):
    _init(self, mqtt_enabled=False)
    POOL["pool"] = self
pools.CameraPool.__init__ = init


def client():
    c = VisionClient(); c.connect(port=PORT)
    return c


def test():
    time.sleep(2)
    s10, s15 = {"fps": 10}, {"fps": 15}
    now = lambda: POOL["pool"].get(SN) and POOL["pool"].get(SN).stream

    a = client(); r = a.camera_add(SN, type="fake", stream=s10); a.camera_record(SN, 1, 5)
    a.close(); time.sleep(0.5)
    ok("the client leaves: the camera stays open", now() == s10 and not CLOSED)
    a = client(); r = a.camera_add(SN, type="fake", stream=s10)
    ok("the same settings: not opened again", len(OPENED) == 1 and "kept" not in r)
    r = a.camera_add(SN, type="fake")
    ok("a setting left out is not asked for", len(OPENED) == 1 and "kept" not in r)
    a.camera_record(SN, 1, 5); a.close()
    a = client(); r = a.camera_add(SN, type="fake", stream=s15)         # at once, as a relaunch
    ok("other settings, nobody else: opened again with them", now() == s15 and CLOSED == [s10] and "kept" not in r, r)
    a.camera_record(SN, 1, 5); time.sleep(0.5)
    ok("... and it records", POOL["pool"].get(SN).history.newest(0, 2).t > 0)

    b = client(); r = b.camera_add(SN, type="fake", stream=s10)
    ok("somebody uses it: it stays, and the reply says so", now() == s15 and r["kept"] == {
        "settings": {"stream": {"asked": s10, "open": s15}}, "used_by": ["127.0.0.1"]}, r)
    b.close(); time.sleep(0.3)
    p = client(); r = p.camera_add(SN, type="fake", stream=s10, hold=False)
    ok("a preview takes it as it is", now() == s15 and "kept" not in r)
    a.close(); time.sleep(0.3)
    a = client(); r = a.camera_add(SN, type="fake", stream=s10)
    ok("... and holds nobody up", now() == s10 and "kept" not in r, r)
    a.detection_add("d", camera_serial_number=SN, detection={"cmd": "aruco"})
    r = a.camera_add(SN, type="fake", stream=s15)
    ok("the caller's own detection keeps it too", now() == s10 and "kept" in r)
    a.detection_remove("d"); r = a.camera_add(SN, type="fake", stream=s15)
    ok("... until it is removed", now() == s15 and "kept" not in r)

    cam = POOL["pool"].get(SN); n = len(OPENED)
    cam.state, cam.msg, PLUGGED["in"] = "down", "USB disconnected", False
    try: a.camera_add(SN, type="fake", stream=s15); said = ""
    except Exception as ex: said = str(ex)
    ok("down and unplugged: adding it says why", "not on USB" in said and cam.state == "down", said)
    PLUGGED["in"] = True; k = len(RECOVERED); time.sleep(4)
    ok("plugged in again: nobody reconnects it", cam.state == "down" and len(RECOVERED) == k)
    a.camera_add(SN, type="fake", stream=s15)
    ok("added again: it is recovered, not opened anew", cam.state == "ok" and len(OPENED) == n)

    b = client(); b.camera_add(SN, type="fake", stream=s15); b.camera_remove(SN)
    ok("remove closes it, however often it was added", now() is None and len(OPENED) == len(CLOSED))
    n = len(OPENED)
    cs = [client() for _ in range(4)]
    ts = [threading.Thread(target=c.camera_add, args=(SN,), kwargs=dict(type="fake", stream=s10)) for c in cs]
    [t.start() for t in ts]; [t.join() for t in ts]
    ok("four at once: opened once", len(OPENED) == n + 1)
    print("FAILED: %s" % FAILS if FAILS else "ALL PASSED", flush=True)


def run():
    try:
        test()
    except Exception:
        traceback.print_exc()
        FAILS.append("crashed")
    os._exit(bool(FAILS))


threading.Thread(target=run, daemon=True).start()       # the server needs the main thread (signals)
asyncio.run(app.run_server(host="127.0.0.1", port=PORT, mqtt_enabled=False))
