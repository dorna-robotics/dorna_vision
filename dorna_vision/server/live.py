"""The live video of a continuous camera, for any page.

    page  --ws /live/ws?camera=<serial>-->  this server  -->  go2rtc
    page  <--------------- video: WebRTC (port 8555) ------------ go2rtc
    go2rtc  --GET /live/<serial>.flv-->  this server  -->  the camera

go2rtc (github.com/AlexxIT/go2rtc 1.11.0, MIT; dorna_vision/live/) does
the streaming: WebRTC, and the same video through the websocket where a
network lets no WebRTC through. It reads a camera only while somebody
watches, once for all who do. Its own API can change anything on this
unit, so it listens on this unit only; a page gets one camera's video and
nothing else. No STUN server is asked: a page reaches the unit by an
address it already has.

WebRTC runs over TCP, not UDP: through a unit's router a UDP connection
can pass its first packet and lose the rest (measured 2026-12-30, remote
connection: 1 of 900 came back) — it connects, then the picture stands.

The page's side is go2rtc's player, served here: /live/player.js.

The video is the camera's own (camera.video: the OAK encodes it); from a
camera without one, the photos of its history, encoded here.
"""
import asyncio
import ctypes
import io
import ipaddress
import json
import os
import signal
import socket
import subprocess
import threading
import time
from fractions import Fraction
from urllib.parse import quote

import tornado.ioloop
import tornado.web
import tornado.websocket

from camera.history import unpack

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "live")
WEBRTC_PORT = 8555
START_S = 5.0
_libc = ctypes.CDLL(None)


def _dies_with_us():
    _libc.prctl(1, signal.SIGTERM)          # PR_SET_PDEATHSIG


class Go2rtc(object):
    """The go2rtc process: started for the first who watches, and again
    if it ended."""

    def __init__(self, server_port, webrtc_port=WEBRTC_PORT):
        self.server_port, self.webrtc_port = server_port, webrtc_port
        self._proc, self._port = None, None
        self._lock = threading.Lock()

    def port(self):
        """The port of its API on this unit, once it answers."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    self._port = s.getsockname()[1]
                config = {"api": {"listen": "127.0.0.1:%d" % self._port}, "rtsp": {"listen": ""}, "srtp": {"listen": ""},
                          "webrtc": {"listen": ":%d" % self.webrtc_port, "ice_servers": [],
                                     "filters": {"networks": ["tcp4", "tcp6"]}},
                          "log": {"level": "warn"}}
                self._proc = subprocess.Popen([os.path.join(HERE, "go2rtc"), "-config", json.dumps(config)],
                                              stdin=subprocess.DEVNULL, preexec_fn=_dies_with_us)
            end = time.monotonic() + START_S
            while True:
                try:
                    socket.create_connection(("127.0.0.1", self._port), 0.2).close()
                    return self._port
                except OSError:
                    if self._proc.poll() is not None or time.monotonic() > end:
                        raise RuntimeError("go2rtc does not start (exit code %s)" % self._proc.poll())
                    time.sleep(0.05)

    def close(self):
        with self._lock:
            if self._proc is not None:
                self._proc.terminate()
                self._proc.wait(5)
                self._proc = None


def encoded(cam):
    """The photos of ``cam``'s history as H.264, as ``camera.video`` gives
    it, at most 2000 px wide."""
    import av
    enc, last = None, 0
    while cam.history is not None:
        try:
            shot = cam.history.newest(last, 3.0)
        except RuntimeError:                # the camera is silent
            return
        last = shot.t
        img = unpack(shot.jpeg, 1 if shot.width <= 2000 else 0.5)
        h, w = (v - v % 2 for v in img.shape[:2])
        if enc is None:
            enc = av.CodecContext.create("libx264", "w")
            enc.width, enc.height, enc.pix_fmt = w, h, "yuv420p"
            enc.framerate = enc.gop_size = max(1, round(cam.history.fps))      # a keyframe a second
            enc.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "26", "maxrate": "3M", "bufsize": "1M"}
        for packet in enc.encode(av.VideoFrame.from_ndarray(img[:h, :w].copy(), format="bgr24")):
            yield bytes(packet), last, packet.is_keyframe


class _Out(object):
    """What a muxer writes, until it is taken."""

    def __init__(self):
        self.parts = []

    def write(self, b):
        self.parts.append(bytes(b))
        return len(b)

    def take(self):
        parts, self.parts = self.parts, []
        return b"".join(parts)


def flv(video):
    """``video`` (camera.video) as FLV, a part per picture. FLV and not the
    bare H.264: it says where a picture ends and when it was taken, so
    go2rtc passes each on at once instead of when the next one comes."""
    import av
    out, mux, t0 = _Out(), None, None
    for data, t, key in video:
        if mux is None:
            first = av.open(io.BytesIO(data), format="h264").streams.video[0]
            mux = av.open(out, "w", format="flv", options={"flush_packets": "1"})
            stream, t0 = mux.add_stream_from_template(first), t
        p = av.Packet(data)
        p.stream, p.time_base, p.is_keyframe = stream, Fraction(1, 1000), key
        p.pts = p.dts = round((t - t0) * 1000)
        mux.mux(p)
        yield out.take()


class CameraVideoHandler(tornado.web.RequestHandler):
    """``GET /live/<serial>.flv`` — the camera's video as it comes. For
    go2rtc: this unit only."""

    def initialize(self, camera_pool):
        self.camera_pool = camera_pool

    async def get(self, sn):
        if not ipaddress.ip_address(self.request.remote_ip).is_loopback:
            raise tornado.web.HTTPError(403)
        cam = self.camera_pool.get(sn)
        if cam is None or cam.history is None:
            raise tornado.web.HTTPError(404, "%s is not a continuous camera", sn)
        loop, chunks = tornado.ioloop.IOLoop.current(), flv(cam.video() or encoded(cam))
        self.set_header("Content-Type", "video/x-flv")
        # its own thread: it lasts as long as somebody watches
        todo, gone = asyncio.Queue(), threading.Event()
        self._gone = gone

        def read():
            try:
                for chunk in chunks:
                    if gone.is_set() or todo.qsize() > 50:      # nobody reads any more
                        break
                    loop.add_callback(todo.put_nowait, chunk)
            finally:
                chunks.close()
                loop.add_callback(todo.put_nowait, None)
        threading.Thread(target=read, daemon=True, name="live-%s" % sn).start()
        try:
            while (chunk := await todo.get()) is not None:
                self.write(chunk)
                await self.flush()
        except tornado.iostream.StreamClosedError:
            pass
        finally:
            gone.set()

    def on_connection_close(self):
        if hasattr(self, "_gone"):
            self._gone.set()


class LiveHandler(tornado.websocket.WebSocketHandler):
    """``/live/ws?camera=<serial>`` — go2rtc's websocket for this one
    camera, passed on as it is."""

    def initialize(self, camera_pool, go2rtc):
        self.camera_pool, self.go2rtc = camera_pool, go2rtc
        self.up = None

    def check_origin(self, origin):         # the page is another server's (the workspace)
        return True

    async def open(self):
        sn = self.get_argument("camera", "")
        cam = self.camera_pool.get(sn)
        if cam is None or cam.history is None:
            return self.close(4404, "not a continuous camera")
        try:
            port = await tornado.ioloop.IOLoop.current().run_in_executor(None, self.go2rtc.port)
            src = "http://127.0.0.1:%d/live/%s.flv" % (self.go2rtc.server_port, quote(sn, safe=""))
            self.up = await tornado.websocket.websocket_connect(
                "ws://127.0.0.1:%d/api/ws?src=%s" % (port, quote(src, safe="")), max_message_size=16 << 20)
        except Exception as ex:
            print("live video of %s: %s" % (sn, ex))
            return self.close(4503, "no live video")
        tornado.ioloop.IOLoop.current().spawn_callback(self._down)

    async def _down(self):
        try:
            while (msg := await self.up.read_message()) is not None:
                await self.write_message(msg, binary=isinstance(msg, bytes))
        except tornado.websocket.WebSocketClosedError:
            pass
        self.close()

    async def on_message(self, msg):
        if self.up is not None:
            await self.up.write_message(msg, binary=isinstance(msg, bytes))

    def on_close(self):
        if self.up is not None:
            self.up.close()


class PlayerHandler(tornado.web.RequestHandler):
    """``GET /live/player.js`` — go2rtc's player, for a page of any server."""

    def get(self):
        self.set_header("Content-Type", "text/javascript")
        self.set_header("Access-Control-Allow-Origin", "*")
        self.set_header("Cache-Control", "no-cache")
        with open(os.path.join(HERE, "video-rtc.js"), "rb") as f:
            self.write(f.read())
