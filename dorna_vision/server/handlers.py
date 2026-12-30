"""
Command handlers.

Each handler is a plain sync function: handler(session, args) -> result.

Return value conventions:
  - dict / list / scalar -> JSON reply payload under {"id": id, **result_wrapping}
  - a tuple (json_dict, binary_bytes) -> JSON reply followed by a binary WS frame

Handlers never touch the websocket directly. The ws_handler dispatches them
onto the right executor and sends replies.

Commands that touch a Detection's state or grab camera frames are routed onto
the camera's single-worker executor (see CAMERA_BOUND in ws_handler). That
executor is resolved from the detection's camera serial number.
"""
import cv2 as cv
import numpy as np
from camera.history import SCALES, unpack


# -------------------- hello --------------------

def hello(session, args):
    from dorna_vision import __version__
    return {"server": "dorna_vision", "version": __version__, "protocol": 1}


# -------------------- camera --------------------

def camera_list(session, args):
    """
    Return all cameras the GUI cares about: attached USB devices plus any
    pool entries (which may include unplugged-but-still-pooled cameras).
    Each item carries:
      attached: bool   True if it is currently visible on the USB bus
      added:    bool   True if it is currently in the server's pool
    """
    hardware = {d["serial_number"]: d for d in session.camera_pool.list_devices()}
    pooled = set(session.camera_pool.list_pool_keys())

    def _channels(sn):
        # The channels a pooled camera actually connected with (set by
        # Camera.connect(channels=...)). None when not pooled yet — the
        # client then can't know the channel set until the camera is added.
        cam = session.camera_pool.get(sn)
        chans = getattr(cam, "_enabled_channels", None) if cam is not None else None
        return sorted(chans) if chans else None

    out = []
    for sn, dev in hardware.items():
        out.append({**dev, "attached": True, "added": sn in pooled,
                    "channels": _channels(sn)})
    for sn in pooled - set(hardware.keys()):
        out.append({"serial_number": sn, "attached": False, "added": True,
                    "camera_type": session.camera_pool.camera_type(sn),
                    "channels": _channels(sn)})
    return {"devices": out}


def camera_add(session, args):
    """Add a camera to the pool. Addressed by ``serial_number``, or —
    for network cameras — by ``ip``.

    THE POOL IS KEYED BY SERIAL, ALWAYS. A GigE camera can be named
    either way, but it is ONE camera: allowing both as pool keys would
    let the same device be pooled twice, once per spelling, each with
    its own connection and reference count. So an ip is RESOLVED to its
    serial here, at the edge, and the ip is passed through to connect()
    — which uses it to reach the camera directly rather than relying on
    broadcast discovery.

    An open camera asked for with other settings (stream, mode, K, ...)
    is opened again with them; not while another client uses it: the reply
    then says ``kept`` — each setting with what was ``asked`` and what it
    is ``open`` with, and the clients in ``used_by``. ``hold`` False: only
    a look (a preview): takes an open camera as it is, holds nobody up.
    """
    args = dict(args)
    serial_number = args.get("serial_number")
    ip = args.get("ip")
    if not serial_number:
        if not ip:
            raise ValueError("serial_number is required (or ip, for a network camera)")
        serial_number = _serial_for_ip(session, ip)
        args["serial_number"] = serial_number
    kept = session.camera_add(**args)
    return {"serial_number": serial_number, **({"kept": kept} if kept else {})}


def _serial_for_ip(session, ip):
    """The serial of the enumerated camera at ``ip``.

    Enumeration is the only authority on the mapping, and it also tells
    the caller something useful when it fails: a camera that does not
    enumerate is either powered off, on another subnet, or — the case
    that cost a bench session — sitting behind a missing SDK runtime.
    """
    for d in session.camera_pool.list_devices():
        if d.get("ip") == ip and d.get("serial_number"):
            return d["serial_number"]
    raise ValueError(
        "no camera enumerated at ip %s — check power and subnet, and that "
        "the vendor runtime is installed (an absent SDK enumerates nothing)"
        % ip)


def bus_connect(session, args):
    """Site-bus handshake: point this unit's device-state publishing at
    the caller's broker. ``host`` defaults to the CALLER's own address
    (the workspace that opened this session) — zero configuration per
    site: the workspace host runs the broker, every unit that serves it
    publishes there (workspace device-guide §8)."""
    host = args.get("host") or getattr(session, "peer_ip", None)
    if not host:
        raise ValueError("no host given and peer address unknown")
    port = int(args.get("port", 1883))
    session.camera_pool.set_broker(host, port)
    obs = getattr(session, "bus_observer", None)
    if obs is not None:
        try:
            obs.set_broker(host, port)
        except Exception:
            pass
    return {"broker": "%s:%s" % (host, port)}


def camera_info(session, args):
    """Live facts for a pooled camera: the mode that actually RUNS and
    the intrinsics in effect right now — get_K/get_D read the ACTIVE
    profile, so these are the true obtained values, not the requested
    config (they differ after a USB fallback)."""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    out = {
        "serial_number": sn,
        "type": session.camera_pool.camera_type(sn),
        "stream": dict(getattr(cam, "stream_actual", None) or cam.stream or {}),
        "requested": dict(cam.stream or {}),
        "mode": getattr(cam, "mode", None),
    }
    try:
        # What is IN EFFECT: every driver's get_K / get_D return the
        # authored override (scaled to the running resolution) when one was
        # passed at connect, else its own (factory / nominal) values, and
        # intr_source says which.
        out["K"] = cam.get_K()
        out["D"] = cam.get_D()
        out["source"] = cam.intr_source
    except Exception as ex:
        out["K"], out["D"], out["intr_error"] = None, None, str(ex)
    out["history"] = cam.history.info() if cam.history is not None else None
    # Focus / exposure / gain / WB — each reported by the camera that has
    # it, absent on the others. A read that fails says so in its entry.
    if hasattr(cam, "focus_info"):
        try:
            out["focus"] = cam.focus_info()
        except Exception as ex:
            out["focus"] = {"supported": False, "error": str(ex)}
    if hasattr(cam, "get_exposure"):
        try:
            out["exposure"] = {"us": cam.get_exposure(),
                               "auto": bool(getattr(cam, "exposure_auto", None))}
        except Exception as ex:
            out["exposure"] = {"error": str(ex)}
    if hasattr(cam, "get_gain"):
        try:
            out["gain"] = {"db": cam.get_gain(), "auto": getattr(cam, "gain_auto", None)}
        except Exception as ex:
            out["gain"] = {"error": str(ex)}
    if hasattr(cam, "white_balance_info"):
        try:
            out["wb"] = cam.white_balance_info()
        except Exception as ex:
            out["wb"] = {"error": str(ex)}
    # Session heals (Hikrobot): how many times the camera's session had
    # to be rebuilt, and the latest — a camera that needs them has a
    # cable, a switch port or a PoE budget to look at.
    if hasattr(cam, "heals"):
        out["heals"] = {"count": cam.heals, "last": cam.last_heal}
    # Why the camera is on a temporary address (the GigE rescue could not
    # hand it back to its DHCP reservation), or None.
    if hasattr(cam, "address_note"):
        out["address_note"] = cam.address_note
    # Stream health (GigE): frames/packets received vs lost since the
    # session started, and the pacing in effect. A camera whose
    # recv_frames stops climbing is dead, whatever the link load says.
    if hasattr(cam, "net_stats"):
        try:
            out["net"] = cam.net_stats()
        except Exception:
            pass
    return out


def camera_focus(session, args):
    """Focus control for cameras that support it (uEye XS).

    args: serial_number + ONE of
      {"mode": "continuous"}                 SDK continuous autofocus
      {"mode": "once"}                       one-shot autofocus, then hold
      {"mode": "manual", "position": N}      pin the lens position
      {"region": [x0, y0, x1, y1]}           region-tune sweep (SLOW,
                                             ~15-30 s): finds the sharpest
                                             manual position for the rect
                                             and pins it; returns it so
                                             the caller can persist it.

    Runs on the camera's executor, so it serializes against grabs.
    """
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    if not hasattr(cam, "focus_apply"):
        raise ValueError("camera %s has no focus control" % sn)
    region = args.get("region")
    if region is not None:
        kw = {}
        if args.get("method"):
            kw["method"] = args["method"]   # "auto" (default) | "af" | "sweep"
        result = cam.focus_region([int(v) for v in region], **kw)
        return {"serial_number": sn, **result, "focus": cam.focus_info()}
    cfg = {k: v for k, v in args.items() if k in ("mode", "position")}
    if not cfg:
        raise ValueError("pass mode/position or region")
    cam.focus_apply(cfg)
    return {"serial_number": sn, "focus": cam.focus_info()}


def camera_exposure(session, args):
    """Sensor exposure control (distinct from the detection pipeline's
    software `intensity`). args: serial_number + ONE of
      {"us": 12500}    pin the integration time, in µs (disables auto)
      {"auto": true}   hand it back to the sensor's auto-shutter
    Neither -> just report. µs throughout — every camera driver's unit
    (D405, uEye XS, Hikrobot, OAK) and camera_cfg's ``exposure``."""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    if not hasattr(cam, "set_exposure"):
        raise ValueError("camera %s has no exposure control" % sn)
    if args.get("us") is not None:
        cam.set_exposure(float(args["us"]))
    elif args.get("auto"):
        cam.auto_exposure(True)
    return {"serial_number": sn,
            "exposure": cam.get_exposure(),
            "auto": bool(getattr(cam, "exposure_auto", None))}


def camera_gain(session, args):
    """Sensor gain, in dB — the GigE camera's ISO. args: serial_number +
    ONE of
      {"db": 0}        pin the gain (disables auto)
      {"auto": true}   hand it back to the sensor's auto gain
    Neither -> just report."""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    if not hasattr(cam, "set_gain"):
        raise ValueError("camera %s has no gain control" % sn)
    if args.get("db") is not None:
        cam.set_gain(float(args["db"]))
    elif args.get("auto"):
        cam.auto_gain(True)
    return {"serial_number": sn,
            "gain": cam.get_gain(),
            "auto": getattr(cam, "gain_auto", None)}


def camera_wb(session, args):
    """White-balance control. args: serial_number + one of
      {"auto": true}   in-camera continuous auto WB
      {"once": true}   converge once on the scene, then hold (Hikrobot) —
                       the camera settles over the next captures
      {"hold": true}   freeze WB at its current convergence — the bench
                       recipe: let auto settle on the lit scene, hold,
                       deterministic color from then on
      {"ratios": {"red": r, "green": g, "blue": b}}
                       pin the ratios (Hikrobot; 1024 = unity) — a
                       measured balance written as numbers
    Neither -> just report. A camera that lacks a mode raises. (The uEye
    XS ISP rejects fixed kelvin/rgb.)"""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    if not hasattr(cam, "white_balance"):
        raise ValueError("camera %s has no white-balance control" % sn)
    cfg = {k: v for k, v in args.items() if k in ("auto", "once", "hold", "ratios")}
    if cfg:
        cam.white_balance(cfg)
    return {"serial_number": sn, "wb": cam.white_balance_info()}


def camera_remove(session, args):
    serial_number = args.get("serial_number")
    if not serial_number:
        raise ValueError("serial_number is required")
    ok = session.camera_remove(serial_number)
    return {"serial_number": serial_number, "removed": ok}


def camera_recover(session, args):
    """Trigger Camera.recover() on the pooled camera with the given serial.

    The Recover button in the GUI calls this. State transitions emitted
    by the camera (recovering → ok or recovering → down) are pushed to
    every connected client through VisionWSHandler.broadcast and (if
    enabled) published to MQTT by the camera's adapter.
    """
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    ok = bool(cam.recover())
    return {"serial_number": sn, "ok": ok, "state": cam.state, "msg": cam.msg}


def camera_get_img(session, args):
    """
    Grab a fresh frame directly from a pooled Camera and return it as JPEG.
    type: "color_img" (default) | "depth_img" | "ir_img"
    """
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)

    kind = args.get("type", "color_img")
    quality = int(args.get("quality", 75))

    _df, _irf, _cf, depth_img, ir_img, color_img, _di, _frames, _ts = cam.get_all()

    if kind == "color_img":
        img = color_img
    elif kind == "depth_img":
        img = depth_img
    elif kind == "ir_img":
        img = ir_img
    else:
        raise ValueError("unknown image type: %s" % kind)

    if img is None:
        raise ValueError("no image available for type %s" % kind)

    ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    meta = {"serial_number": sn, "type": kind, "shape": list(img.shape), "encoding": "jpeg", "quality": quality}
    return (meta, buf.tobytes())


# -------------------- a continuous camera --------------------
#
# The camera keeps its photos of the last seconds in memory (camera/history.py).
# These three read that memory: they never touch the camera, so they run
# beside its detections (not in CAMERA_BOUND) and slow none of them.

def _recorder(session, args):
    """The camera, when it is a continuous one."""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    cam = session.camera_pool.get(sn)
    if cam is None:
        raise ValueError("camera not found: %s" % sn)
    if cam.history is None:
        raise ValueError("camera %s does not record: camera_record first" % sn)
    return cam


def _scale(args):
    scale = args.get("scale", 1)
    if scale not in SCALES:
        raise ValueError("scale must be 1, 0.5 or 0.25, got %r" % (scale,))
    return scale


def _shot_meta(shot):
    return {"t": round(shot.t, 3), **shot.info}


def camera_record(session, args):
    """Make a pooled camera continuous: it keeps its photos of the last
    ``history_s`` seconds, ``fps`` a second, in this server's memory. It
    lasts as long as this connection; ``history_s: 0`` ends it now. ->
    what it keeps."""
    sn = args.get("serial_number")
    if not sn:
        raise ValueError("serial_number is required")
    history_s = float(args.get("history_s", 0))
    session.camera_record(sn, history_s, float(args["fps"]) if history_s else 0)
    history = session.camera_pool.get(sn).history
    return {"serial_number": sn, "history": history.info() if history is not None else None}


def camera_photo(session, args):
    """One photo of a continuous camera as JPEG: the last one taken before
    ``before``, or the first one taken after ``after`` (time.time(); waits
    for it, at most ``timeout`` s). ``scale`` 1 (as the camera made it),
    0.5 or 0.25 at ``quality``. The reply says when it was taken (``t``),
    its full ``size`` and the camera's settings for it."""
    history, scale = _recorder(session, args).history, _scale(args)
    shot = history.photo(before=args.get("before"), after=args.get("after"),
                         timeout=float(args.get("timeout", 3.0)))
    jpeg = shot.jpeg
    if scale != 1:
        ok, buf = cv.imencode(".jpg", unpack(jpeg, scale),
                              [int(cv.IMWRITE_JPEG_QUALITY), int(args.get("quality", 90))])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        jpeg = buf.tobytes()
    return ({**_shot_meta(shot), "size": [shot.width, shot.height], "scale": scale}, jpeg)


def camera_clip(session, args):
    """What a continuous camera saw from ``t0`` to ``t1``, as one reply:
    the photo nearest to ``t1`` in full (the first ``photo_bytes`` of the
    binary) and all of them as an MP4 at ``scale`` (the rest). ``photo`` /
    ``frames`` say when each was taken; a frame's place in the video is its
    own time since the first."""
    history, scale = _recorder(session, args).history, _scale(args)
    t0, t1 = float(args["t0"]), float(args["t1"])
    shots = history.between(t0, t1, timeout=float(args.get("timeout", 3.0)))
    last = shots[-1]
    video = _mp4([(s.t, unpack(s.jpeg, scale)) for s in shots], history.fps)
    return ({"photo": _shot_meta(last), "photo_bytes": len(last.jpeg),
             "frames": [_shot_meta(s) for s in shots],
             "size": [last.width, last.height], "scale": scale}, last.jpeg + video)


def detection_photo(session, args):
    """Run a detection on a continuous camera's newest picture, once it is
    one taken later than ``after`` (time.time(); waits for it), at
    ``scale`` (camera.look: the OAK has a small channel for 0.25). For
    something that looks all the time: the camera is not asked for a
    photo, so it runs beside every other detection. ``roi`` as the
    detection's, in the camera's pixels, for this run.
    ``camera_in_world``: where the lens is (cam_fit starts there; scale 1). -> ``valid`` (the
    camera's pixels), ``t``, ``size``, ``area`` (the outlines of what was
    looked at, [] = everything); with ``img`` True, or when something
    was found, the picture as the detection draws it (a JPEG)."""
    name = args.get("name")
    if not name:
        raise ValueError("name is required")
    det = session.detection_get(name)
    scale = _scale(args)
    cam = _recorder(session, {"serial_number": session.detection_camera_serial_number(name)})
    img, t, size = cam.look(float(args["after"]), scale, timeout=float(args.get("timeout", 3.0)))
    optics = None
    if args.get("camera_in_world") is not None:
        if scale != 1:
            raise ValueError("camera_in_world needs scale 1: K belongs to the full photo")
        optics = {"K": np.array(cam.get_K()), "D": np.array(cam.get_D()), "camera_in_world": args["camera_in_world"]}
    valid, area = det.run_photo(img, t, scale, roi=args.get("roi"), optics=optics)
    reply = {"name": name, "valid": _to_jsonable(valid), "t": t,
             "size": list(size), "scale": scale, "area": area}
    if not valid and not args.get("img"):
        return reply
    ok, buf = cv.imencode(".jpg", det.img, [int(cv.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return (reply, buf.tobytes())


def _mp4(pictures, fps):
    """[(time, BGR image)] -> H.264 MP4 bytes; every frame keeps its own
    time (1/1000 s). crf 20: about as good as the photos it is made of. A
    key frame every 10, so a viewer can step to any moment."""
    import io
    from fractions import Fraction
    import av
    h, w = pictures[0][1].shape[:2]
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as mp4:
        stream = mp4.add_stream("libx264", rate=max(1, round(fps)))
        stream.width, stream.height, stream.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.thread_count = 2
        stream.codec_context.gop_size = 10
        stream.options = {"preset": "veryfast", "crf": "20", "bf": "0"}
        for t, img in pictures:
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:stream.height, :stream.width]), format="bgr24")
            frame.time_base = Fraction(1, 1000)
            frame.pts = round((t - pictures[0][0]) * 1000)
            mp4.mux(stream.encode(frame))
        mp4.mux(stream.encode())
    return out.getvalue()


# -------------------- robot --------------------

def robot_add(session, args):
    host = args.get("host")
    if not host:
        raise ValueError("host is required")
    port = args.get("port", 443)
    timeout = args.get("timeout", 5)
    model = args.get("model", "dorna_ta")
    config = args.get("config", None)
    session.robot_add(host=host, port=port, timeout=timeout, model=model, config=config)
    return {"host": host}


def robot_remove(session, args):
    host = args.get("host")
    if not host:
        raise ValueError("host is required")
    ok = session.robot_remove(host)
    return {"host": host, "removed": ok}


# -------------------- detection --------------------

def detection_add(session, args, data=None):
    """
    Create a Detection in this client's session.

    If `data` is provided (i.e. the client sent a binary frame after the
    envelope), it's the ML model weights. We splat them into a per-call
    temp file just long enough for Detection.__init__ to load them into
    memory, then delete it — no model file lingers on disk past this call.
    """
    import os
    import tempfile

    args = dict(args)
    name = args.pop("name", None)
    if not name:
        raise ValueError("name is required")
    # A config file ON THIS UNIT (``config: {"server": path}``): its
    # settings, file paths made absolute against its folder, with the
    # inline keys winning key by key (dorna_vision.config). A config on
    # the client's computer arrives already merged by the client.
    effective = None
    cfg_ref = args.pop("config", None)
    if cfg_ref is not None:
        from dorna_vision.config import deep_merge, load_config
        if not (isinstance(cfg_ref, dict) and "server" in cfg_ref):
            raise ValueError('config here is {"server": path}; a file on the client is read by the client')
        args = deep_merge(load_config(cfg_ref["server"], server_images=True), args)
        det = args.get("detection") or {}
        if det.get("cmd") == "vlm":
            # the key of a config on this unit is read here, and travels
            # on as vlm_key like a client's — never inside the detection
            from dorna_vision.vlm import preset_key
            det = dict(det)
            k, kp = det.pop("key", ""), det.pop("key_path", "")
            args["vlm_key"] = preset_key(k, kp, os.path.dirname(os.path.abspath(
                os.path.expanduser(cfg_ref["server"]))))
            args["detection"] = det
        effective = {k: v for k, v in args.items() if k != "vlm_key"}
    camera_serial_number = args.pop("camera_serial_number", None)
    robot_host = args.pop("robot_host", None)

    tmp_path = None
    try:
        if data:
            # The model's type and engine, from the pickle: the cmd is its
            # meta.type when the caller didn't pre-set one — the GUI just
            # hands us a model file without asking the user "is this OD or
            # SEG or KP…?"; the answer is baked into the pickle by training.
            # A file that is no model is refused here, with what it is.
            import pickle
            from dorna_vision.ai import model_info
            model = model_info(pickle.loads(data))
            det_pkg = dict(args.get("detection") or {})
            if "cmd" not in det_pkg:
                det_pkg["cmd"] = model["type"]
            # Pick a sensible suffix from the existing path hint, else .pkl
            suffix = ".pkl"
            hint = det_pkg.get("path") or ""
            ext = os.path.splitext(str(hint))[1]
            if ext:
                suffix = ext
            # Inside the try: a write that fails (a full or failing
            # disk) still has its file removed by the finally.
            fd, tmp_path = tempfile.mkstemp(prefix="dorna_vision_model_", suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            det_pkg["path"] = tmp_path
            args["detection"] = det_pkg

        session.detection_add(
            name=name,
            camera_serial_number=camera_serial_number,
            robot_host=robot_host,
            **args,
        )
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # Echo the detected/effective cmd (and a sent model's engine) back so
    # the GUI can filter the runtime method picker without having to ask
    # the user up front.
    # (Never the args themselves: a vlm detection's carry its key.)
    cmd = (args.get("detection") or {}).get("cmd")
    out = {"name": name, "cmd": cmd}
    if data:
        out["engine"] = model["engine"]             # the playground shows each engine's own fields
    if effective is not None:
        out["config"] = _to_jsonable(effective)      # what the merge produced (never the key)
    return out


def model_prepare(session, args, data=None):
    """
    Make an ML model ready on this unit — once per new .pkl; detection_add
    loads only a prepared model. TensorRT (the Jetson): its engine is
    built and cached (minutes). OpenVINO (the Pi): nothing to build. The
    model is the binary frame (a .pkl on the client), else ``path``, a
    .pkl on this unit. Returns {"built", "seconds"}: built False = nothing
    was built.
    """
    import os
    import tempfile
    from dorna_vision.ai import prepare

    if data:
        fd, tmp_path = tempfile.mkstemp(prefix="dorna_vision_model_", suffix=".pkl")
        try:                      # the write too: a failed write is removed
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            return prepare(tmp_path)
        finally:
            os.unlink(tmp_path)
    path = args.get("path")
    if not path:
        raise ValueError("model_prepare needs the model: a .pkl sent with the call, or path on this unit")
    return prepare(os.path.expanduser(path))


def detection_run(session, args):
    args = dict(args)
    name = args.pop("name", None)
    if not name:
        raise ValueError("name is required")
    use_last = args.pop("use_last", False)
    det = session.detection_get(name)

    data = args.pop("data", None)
    camera_in_world = args.pop("camera_in_world", None)
    if use_last and det.camera_data is not None:
        data = det.camera_data           # carries its capture's camera_in_world
    elif camera_in_world is not None:
        det.get_camera_data(data=data, camera_in_world=camera_in_world)
        data = det.camera_data

    valid = det.run(data=data, **args)
    return {"name": name, "valid": _to_jsonable(valid)}


def detection_capture(session, args):
    """Server-side: capture a fresh atomic snapshot (camera frames + robot
    joint angles) for the named detection and cache it on ``det.camera_data``.

    This is the capture half of the bulletproof capture→run pattern: the
    orchestrator calls this first, and only on ``ok=true`` proceeds to
    ``detection_run(name, use_last=True)``. Detection therefore *only*
    runs on a confirmed-fresh frame — no silent fallback to a stale
    cache, no half-data.

    The optional ``data`` arg passes straight through to
    ``Detection.get_camera_data`` and accepts:
      * ``None`` (default) — live camera; raises on hardware failure.
      * ``dict``           — pre-fetched payload (replay / cross-detection).
      * ``str``            — server-local image path (file replay).

    Failures (camera USB unavailable, missing file, etc.) propagate as
    ``ok=false`` with a human message; the caller decides whether to
    retry / pause. ``robot.joint()`` inside ``get_camera_data`` is
    already wrapped in its own try/except (joint stays None on failure)
    — we only fail the whole capture if the camera itself can't deliver
    frames, which is the semantic the orchestrator cares about.
    """
    name = args.get("name")
    if not name:
        raise ValueError("name is required")
    data = args.get("data")
    camera_in_world = args.get("camera_in_world")
    focus = args.get("focus")
    frames_avg = args.get("frames_avg")
    det = session.detection_get(name)
    try:
        det.get_camera_data(data=data, camera_in_world=camera_in_world,
                            focus=focus,
                            frames_avg=frames_avg)   # populates det.camera_data; raises on failure
    except Exception as ex:
        return {"name": name, "ok": False, "msg": f"{type(ex).__name__}: {ex}"}
    cam = det.camera_data or {}
    return {
        "name": name,
        "ok": True,
        "ts": cam.get("timestamp"),
        "has_joint": cam.get("joint") is not None,
    }


def detection_get_img(session, args):
    name = args.get("name")
    if not name:
        raise ValueError("name is required")
    kind = args.get("type", "img")
    quality = int(args.get("quality", 85))
    det = session.detection_get(name)

    cam_data = det.retval.get("camera_data") if det.retval else None
    img = None
    if kind == "img":
        img = getattr(det, "img", None) if cam_data is None else cam_data.get("img", getattr(det, "img", None))
    elif kind == "img_roi":
        img = cam_data.get("img_roi") if cam_data else None
    elif kind == "img_thr":
        img = getattr(det, "img_thr", None)
    elif kind in ("color_img", "depth_img", "ir_img"):
        img = cam_data.get(kind) if cam_data else None
    else:
        raise ValueError("unknown image type: %s" % kind)

    if img is None:
        raise ValueError("no image available for type %s" % kind)

    # PREVIEW-ONLY DOWNSCALE. Detection has already run at full
    # resolution — this only shrinks the picture being shipped to a
    # browser. On a 3072x2048 sensor the annotated JPEG is ~750 KB and
    # the client must decode 6.3 MP every frame; measured on the bench
    # that capped live view at 1.7 fps while the server itself could
    # produce 9.3.
    #
    # The reply carries source_shape and scale so a caller can map a
    # click back to real pixels. Anything that returns COORDINATES
    # (detection_xyz, detection_pixel, the ROI editor) keeps working in
    # full-resolution space and must not use this.
    src_h, src_w = img.shape[:2]
    scale = 1.0
    max_side = args.get("max_side")
    if max_side:
        longest = max(src_h, src_w)
        if longest > int(max_side):
            scale = int(max_side) / float(longest)
            img = cv.resize(img, (max(1, int(round(src_w * scale))),
                                  max(1, int(round(src_h * scale)))),
                            interpolation=cv.INTER_AREA)

    ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    meta = {"name": name, "type": kind, "shape": list(img.shape),
            "source_shape": [src_h, src_w], "scale": round(scale, 6),
            "encoding": "jpeg", "quality": quality}
    return (meta, buf.tobytes())


def detection_xyz(session, args):
    name = args.get("name")
    pxl = args.get("pxl")
    if not name or pxl is None:
        raise ValueError("name and pxl are required")
    det = session.detection_get(name)
    return {"name": name, "xyz": _to_jsonable(det.xyz(pxl))}


def detection_pixel(session, args):
    name = args.get("name")
    xyz = args.get("xyz")
    if not name or xyz is None:
        raise ValueError("name and xyz are required")
    det = session.detection_get(name)
    return {"name": name, "pxl": _to_jsonable(det.pixel(xyz))}


def detection_box_corners(session, args):
    name = args.get("name")
    box = args.get("box")
    if not name or box is None:
        raise ValueError("name and box are required")
    det = session.detection_get(name)
    # Optional caller-supplied intrinsics (K, D), used instead of the live
    # feed's. They arrive over JSON as plain lists; box_to_corners builds the
    # shim. Omit both to use whatever the last run() left in camera_data.
    K = args.get("K")
    D = args.get("D")
    return {"name": name,
            "corners": _to_jsonable(det.box_to_corners(box, K=K, D=D))}


def detection_grasp(session, args):
    from dorna_vision import grasp as grasp_mod

    args = dict(args)
    name = args.pop("name", None)
    if not name:
        raise ValueError("name is required")
    det = session.detection_get(name)

    required = ("target_id", "target_rvec", "gripper_opening", "finger_wdith", "finger_location")
    for k in required:
        if k not in args:
            raise ValueError("missing arg: %s" % k)

    best_rvec = grasp_mod.collision_free_rvec(
        target_id=args["target_id"],
        target_rvec=args["target_rvec"],
        gripper_opening=args["gripper_opening"],
        finger_wdith=args["finger_wdith"],
        finger_location=args["finger_location"],
        detection_obj=det,
        mask_type=args.get("mask_type", "bb"),
        prune_factor=args.get("prune_factor", 2),
        num_steps=args.get("num_steps", 360),
        search_angle=tuple(args.get("search_angle", (0, 360))),
    )
    return {"name": name, "rvec": _to_jsonable(best_rvec)}


def detection_remove(session, args):
    name = args.get("name")
    if not name:
        raise ValueError("name is required")
    ok = session.detection_remove(name)
    return {"name": name, "removed": ok}


def detection_list(session, args):
    return {"detections": session.detection_list()}


# -------------------- dynamic RPC --------------------

def call(session, args, data=None):
    """
    Generic RPC: call any method on a pooled Detection / Camera / Dorna.

    If `data` is present (the client sent a binary frame after the
    envelope), it gets spliced into kwargs as the `data` keyword. The
    canonical use is `vc.detection(name).run(data=<image bytes>)` — the
    bytes flow straight through cv.imdecode in Detection.run, no temp
    file on the server.

    {"cmd": "call", "args": {
        "target":  "detection" | "camera" | "robot",
        "name":    <detection name | camera serial_number | robot name>,
        "method":  "<method-name-on-the-underlying-object>",
        "args":    [...],      # positional args (optional)
        "kwargs":  {...}       # keyword args  (optional)
    }}
    """
    target = args.get("target")
    name = args.get("name")
    method = args.get("method")
    call_args = args.get("args", []) or []
    call_kwargs = dict(args.get("kwargs", {}) or {})

    if data is not None:
        # The binary frame is encoded image bytes (typically a JPEG/PNG
        # for detection.run). Decode here and feed it through the
        # "keep current camera_data" branch in Detection.get_camera_data
        # so the run uses the bytes directly — no temp file, no disk.
        import time
        import numpy as np
        import cv2 as cv

        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv.imdecode(arr, cv.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode image bytes")
        feed = "color_img"
        if target == "detection":
            try:
                det = session.detection_get(name)
                feed = getattr(det, "feed", "color_img") or "color_img"
            except Exception:
                pass
        call_kwargs["data"] = {feed: img, "timestamp": time.time()}

    if not target or not name or not method:
        raise ValueError("target, name, method are required")
    if method.startswith("_"):
        raise ValueError("private names are not exposed")

    obj = _resolve_target(session, target, name)
    if not hasattr(obj, method):
        raise ValueError("%s has no attribute: %s" % (target, method))

    attr = getattr(obj, method)
    if callable(attr):
        result = attr(*list(call_args), **call_kwargs)
        kind = "method"
    else:
        # Plain attribute access — args/kwargs are ignored
        result = attr
        kind = "attribute"

    return {"target": target, "name": name, "method": method, "kind": kind,
            "result": _to_jsonable(result)}


def _resolve_target(session, target, name):
    if target == "detection":
        return session.detection_get(name)
    if target == "camera":
        cam = session.camera_pool.get(name)
        if cam is None:
            raise ValueError("camera not found: %s" % name)
        return cam
    if target == "robot":
        robot = session.robot_pool.get(name)
        if robot is None:
            # Lazy acquire with defaults; explicit robot_add can override.
            robot = session.robot_pool.acquire(host=name)
        return robot
    raise ValueError("unknown target: %s" % target)


# -------------------- dispatch table --------------------

HANDLERS = {
    "hello": hello,
    "camera_list": camera_list,
    "camera_add": camera_add,
    "camera_info": camera_info,
    "bus_connect": bus_connect,
    "camera_remove": camera_remove,
    "camera_recover": camera_recover,
    "camera_focus": camera_focus,
    "camera_exposure": camera_exposure,
    "camera_gain": camera_gain,
    "camera_wb": camera_wb,
    "camera_record": camera_record,
    "camera_photo": camera_photo,
    "camera_clip": camera_clip,
    "detection_photo": detection_photo,
    "camera_get_img": camera_get_img,
    "robot_add": robot_add,
    "robot_remove": robot_remove,
    "model_prepare": model_prepare,
    "detection_add": detection_add,
    "detection_list": detection_list,
    "detection_run": detection_run,
    "detection_capture": detection_capture,
    "detection_get_img": detection_get_img,
    "detection_xyz": detection_xyz,
    "detection_pixel": detection_pixel,
    "detection_box_corners": detection_box_corners,
    "detection_grasp": detection_grasp,
    "detection_remove": detection_remove,
    "call": call,
}

# Commands that MAY take a binary frame from the client immediately after
# their JSON envelope (when the envelope sets binary_follows=true). The
# handler signature for these is (session, args, data) where data is bytes
# or None. Used to ship images and ML model weights inline rather than
# staging them on the server's filesystem.
BINARY_INBOUND = {
    "model_prepare",   # binary = ML model bytes (made ready on this unit, the bytes discarded)
    "detection_add",   # binary = ML model bytes (loaded into Detection then discarded)
    "call",            # binary = the 'data' kwarg for whatever method is being called (e.g. detection.run)
}

# Commands that must run on the camera's single-worker executor so they
# serialize against detection_run. The detection name in args resolves to a
# camera serial number via session.detection_camera_serial_number().
CAMERA_BOUND = {
    "camera_info",
    "detection_run",
    "detection_capture",
    "detection_get_img",
    "detection_xyz",
    "detection_pixel",
    "detection_box_corners",
    "detection_grasp",
    "camera_get_img",
    "camera_recover",
    "camera_focus",
    "camera_exposure",
    "camera_gain",
    "camera_wb",
    "camera_record",
}


# -------------------- json helpers --------------------

# Numpy arrays larger than this get replaced with a short placeholder dict.
# Keeps the full retval reachable without dumping ~1 MB images into JSON.
# 1024 elements comfortably covers all real intrinsics / calibration / detection
# metadata (3x3, 4x4, Nx2 corners, etc.) and shortens anything image-sized.
_MAX_ARRAY_ELEMENTS = 1024


def _to_jsonable(obj):
    """
    Convert anything to a JSON-safe value.
      * numpy arrays: small -> .tolist(); large -> shape/dtype placeholder
      * numpy scalars -> Python scalar
      * dict / list / tuple: recurse
      * plain scalars / str / None: passthrough
      * anything else: placeholder dict with the type name
    """
    import numpy as np

    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        if obj.size <= _MAX_ARRAY_ELEMENTS:
            return obj.tolist()
        return {
            "_placeholder": "ndarray",
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "size": int(obj.size),
        }
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    # Unknown type (pyrealsense2 frames, custom classes, etc.) — keep the
    # field reachable but mark it so the client can see what was there.
    return {"_placeholder": "nonserializable", "type": type(obj).__name__}
