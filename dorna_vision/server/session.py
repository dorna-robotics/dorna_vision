import threading

from dorna_vision.detect import Detection


class ClientSession(object):
    """
    Per-websocket-connection state.

    Owns:
      - a detection pool keyed by client-supplied name, scoped to this client

    Cameras and robots are server-global. Disconnecting does not release
    them: they live until somebody calls camera_remove / robot_remove, or
    the server shuts down. While this client is connected, a camera it
    added or has a detection on is not opened again with other settings
    (CameraPool.acquire).
    """

    def __init__(self, camera_pool, robot_pool, captures_dir):
        self.camera_pool = camera_pool
        self.robot_pool = robot_pool
        # The server's captures folder (the Files page's): every detection
        # this session adds saves a relative display.save_img /
        # save_img_roi path there (Detection.files_root).
        self.captures_dir = captures_dir

        self._lock = threading.Lock()
        self._detections = {}                      # name -> Detection
        self._detection_camera_serial = {}         # name -> camera serial_number (for executor lookup)
        self._recording = set()                    # cameras this client made continuous
        # Client save: the websocket handler sets this to its sink; every
        # detection this session adds sends its client_save_img frames
        # through it, so they reach only the client that owns the detection.
        self.push_sink = None

    # ---------------- camera (server-global) ----------------

    def camera_add(self, serial_number, hold=True, **connect_kwargs):
        """-> the settings asked for that the camera does not have (None:
        it has them all), CameraPool.acquire."""
        return self.camera_pool.acquire(serial_number, self, hold, **connect_kwargs)[1]

    def camera_remove(self, serial_number):
        self.camera_pool.release(serial_number)
        return True

    def camera_record(self, serial_number, history_s, fps):
        """Continuous from now on, for as long as this client is connected
        (``close``); ``history_s`` 0 ends it."""
        if history_s:
            self.camera_pool.record(serial_number, self, history_s, fps)
            self._recording.add(serial_number)
        else:
            self.camera_pool.record_stop(serial_number, self)
            self._recording.discard(serial_number)

    # ---------------- robot (server-global) ----------------

    def robot_add(self, host, port=443, timeout=5, model="dorna_ta", config=None):
        return self.robot_pool.acquire(host=host, port=port, timeout=timeout, model=model, config=config)

    def robot_remove(self, host):
        self.robot_pool.release(host)
        return True

    # ---------------- detection (per-client) ----------------

    def detection_add(self, name, camera_serial_number=None, robot_host=None, **detection_kwargs):
        with self._lock:
            if name in self._detections:
                raise ValueError("detection name already exists: %s" % name)

        cam = None
        if camera_serial_number is not None:
            cam = self.camera_pool.get(camera_serial_number)
            if cam is None:
                raise ValueError("camera not found: %s" % camera_serial_number)

        robot = None
        if robot_host is not None:
            robot = self.robot_pool.get(robot_host)
            if robot is None:
                # Lazy acquire with defaults (port=443, model=dorna_ta).
                # For non-defaults, the client can call robot_add explicitly first.
                robot = self.robot_pool.acquire(host=robot_host)

        # The key of a vlm detection travels as its own argument and is
        # handed to the Detection privately — never inside detection_kwargs
        # (kept public on the Detection) or anything echoed back.
        vlm_key = detection_kwargs.pop("vlm_key", None)
        det_cfg = detection_kwargs.get("detection")
        if isinstance(det_cfg, dict) and det_cfg.get("cmd") == "vlm":
            detection_kwargs["detection"] = {**det_cfg, "log_name": name}
        det = Detection(camera=cam, robot=robot, **detection_kwargs)
        det.files_root = str(self.captures_dir)
        if isinstance(det_cfg, dict) and det_cfg.get("cmd") == "vlm":
            if not vlm_key:                 # misconfiguration fails the ADD, never a run
                raise ValueError(f"vlm detection {name!r}: no key — give key, or key_path "
                                 f"(a file holding just the key)")
            det.set_vlm_key(vlm_key)
        if self.push_sink is not None:
            sink = self.push_sink
            det.push_fn = lambda kind, img, ts, target: sink(name, kind, img, ts, target)

        with self._lock:
            self._detections[name] = det
            self._detection_camera_serial[name] = camera_serial_number
        if camera_serial_number is not None:
            self.camera_pool.use(camera_serial_number, self)
        return det

    def detection_get(self, name):
        with self._lock:
            det = self._detections.get(name)
        if det is None:
            raise ValueError("detection not found: %s" % name)
        return det

    def detection_camera_serial_number(self, name):
        with self._lock:
            return self._detection_camera_serial.get(name)

    def detects_on(self, camera_serial_number):
        with self._lock:
            return camera_serial_number in self._detection_camera_serial.values()

    def detection_remove(self, name):
        with self._lock:
            det = self._detections.pop(name, None)
            self._detection_camera_serial.pop(name, None)
        if det is None:
            return False
        try:
            det.close()
        except Exception:
            pass
        return True

    def detection_list(self):
        with self._lock:
            out = []
            for name, det in self._detections.items():
                cmd = None
                try:
                    if isinstance(det.detection, dict):
                        cmd = det.detection.get("cmd")
                except Exception:
                    pass
                out.append({
                    "name": name,
                    "camera_serial_number": self._detection_camera_serial.get(name),
                    "cmd": cmd,
                })
            return out

    # ---------------- cleanup ----------------

    def close(self):
        """Called when the websocket disconnects. Releases this client's
        detections and ends its continuous cameras (on each camera's own
        executor: the thread that calls this must not wait for a camera)."""
        self.camera_pool.leave(self)
        for sn in self._recording:
            ex = self.camera_pool.executor(sn)
            if ex is not None:
                ex.submit(self.camera_pool.record_stop, sn, self)
        self._recording.clear()
        with self._lock:
            dets = dict(self._detections)
            self._detections.clear()
            self._detection_camera_serial.clear()

        for det in dets.values():
            try:
                det.close()
            except Exception:
                pass
