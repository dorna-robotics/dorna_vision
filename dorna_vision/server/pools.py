import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from camera import Camera, UEyeXS, HikRobot, Oak
from dorna2 import Dorna

from dorna_devices import MQTTDeviceAdapter, AutoRecover


log = logging.getLogger(__name__)

# Camera type registry — ``camera_add`` picks the driver via the "type"
# key in camera_cfg (default "d405", the RealSense). Every driver
# duck-types the same Device-protocol + capture surface, so the pool,
# the MQTT adapter and Detection treat them identically.
HIK_DEFAULT_BANDWIDTH_MBPS = 400   # per free-running Hikrobot camera; see acquire()

CAMERA_TYPES = {
    "d405": Camera,
    "ueye_xs": UEyeXS,
    "hikrobot": HikRobot,
    "oak": Oak,             # Luxonis OAK over USB (OAK-1 W, ...): color, factory intrinsics
}


class _AutoRecoveringCamera:
    """Thin wrapper that routes recover() through an AutoRecover loop.

    MQTTDeviceAdapter calls ``device.recover()`` on operator-initiated
    cmds and expects a bool back. We swap the single-attempt behavior
    for a non-blocking trigger of the retry loop — same path as hotplug
    recovery, so operator and automatic flows share one mechanism.
    Returns True (queued); the actual outcome flows through state events.
    """

    def __init__(self, cam, auto_recover):
        self._cam = cam
        self._auto = auto_recover

    def __getattr__(self, name):
        # Delegate everything not overridden to the real Camera.
        return getattr(self._cam, name)

    def recover(self):
        self._auto.trigger()
        return True


class CameraPool(object):
    """
    The open cameras, camera.Camera instances keyed by serial number. A
    camera stays open when the client that added it leaves: the next
    launch does not wait for it.

    - acquire() connects on first add; asked with other settings than it
      was opened with, it opens the camera again — unless another client
      that is connected uses it (``use`` / ``leave``): then it stays as it
      is, and the caller is told
    - release() closes it, whoever uses it
    - executor(serial_number) returns a single-worker executor scoped to that
      camera so frame grabs and detections on the same camera serialize,
      while different cameras run in parallel

    Each acquired camera is also wrapped in an MQTTDeviceAdapter that
    publishes its health (info + state) per docs/device-guide.md, and
    an AutoRecover loop that auto-retries reconnection when the camera's
    USB comes back. Pass ``mqtt_enabled=False`` to disable (e.g. unit
    tests, dev boxes with no broker reachable).
    """

    def __init__(
        self,
        *,
        mqtt_enabled: bool = True,
        mqtt_broker_host: Optional[str] = None,
        mqtt_broker_port: Optional[int] = None,
        mqtt_critical: bool = True,
    ):
        self._lock = threading.Lock()
        self._cameras = {}      # serial_number -> Camera | UEyeXS
        self._opened = {}       # serial_number -> the settings it was opened with
        self._users = {}        # serial_number -> the connected sessions that use it
        self._opening = threading.Lock()    # one camera opens or closes at a time
        self._executors = {}    # serial_number -> ThreadPoolExecutor(max_workers=1)
        self._adapters = {}     # serial_number -> MQTTDeviceAdapter
        self._recovers = {}     # serial_number -> AutoRecover
        self._types = {}        # serial_number -> "d405" | "ueye_xs"
        self._recording = {}    # serial_number -> the sessions that want it continuous

        self._mqtt_enabled = mqtt_enabled
        self._mqtt_broker_host = mqtt_broker_host
        self._mqtt_broker_port = mqtt_broker_port
        self._mqtt_critical = mqtt_critical

        # Touch the Camera class once so its singleton rs.context() and
        # hotplug callback are wired up at server start. After this, the
        # cached rs._all_device list updates automatically when devices
        # are plugged in / unplugged.
        Camera()

    def list_devices(self):
        # RealSense: no refresh call needed — the hotplug callback registered
        # inside Camera() keeps rs._all_device current. uEye: enumerated on
        # demand (returns [] when the IDS SDK isn't installed).
        out = [{k: v for k, v in d.items() if k != "obj"} | {"camera_type": "d405"}
               for d in Camera().all_device()]
        out.extend(UEyeXS.all_device())
        # HikRobot: GigE, enumerated on demand over the network (returns
        # [] when the MVS runtime is absent — and says why, once).
        # Entries carry BOTH serial_number and ip; the pool keys on the
        # serial like every other type, and the ip is what connect()
        # uses to reach it.
        out.extend(HikRobot.all_device())
        # OAK (Luxonis, USB): enumerated without booting the camera
        # ([] when depthai is absent — and says why, once). The serial
        # is the device id (MXID).
        out.extend(Oak.all_device())
        return out

    def camera_type(self, serial_number):
        with self._lock:
            return self._types.get(serial_number)

    # Applied to the open camera (acquire), or no setting of it.
    NOT_OPENING = ("focus", "wb", "exposure", "gain", "ip", "max_tries", "raise_on_fail",
                   "recover_on_fail", "device_wait_sec")

    def _changed(self, serial_number, connect_kwargs):
        """The settings the caller states that the open camera was not
        opened with: {name: (asked, open with)}. One it leaves out is not
        asked for; None is the camera's default, as when it was left out."""
        opened = self._opened[serial_number]
        return {k: (v, opened.get(k)) for k, v in connect_kwargs.items()
                if k not in self.NOT_OPENING and v != opened.get(k)}

    def use(self, serial_number, session):
        """``session`` works with this camera, until it leaves."""
        with self._lock:
            if serial_number in self._cameras:
                self._users[serial_number].add(session)

    def leave(self, session):
        """The client is gone; its cameras stay open."""
        with self._lock:
            for users in self._users.values():
                users.discard(session)

    def acquire(self, serial_number, session=None, hold=True, **connect_kwargs):
        """The camera, open -> (camera, kept). ``kept``: the settings asked
        for that it does not have, because the clients ``used_by`` use it
        with others; None when it has them all. ``hold`` False: only a
        look — an open camera is taken as it is, and nobody waits for the
        caller to leave."""
        with self._opening:
            kept = None
            with self._lock:
                cam = self._cameras.get(serial_number)
                if cam is not None and not hold:
                    return cam, None
                changed = self._changed(serial_number, connect_kwargs) if cam is not None else {}
                # the caller's own detections hold the open camera too
                others = [s for s in self._users.get(serial_number, ())
                          if s is not session or s.detects_on(serial_number)]
            if changed and others:
                kept = {"settings": {k: {"asked": a, "open": o} for k, (a, o) in changed.items()},
                        "used_by": sorted({str(getattr(s, "peer_ip", None)) for s in others})}
            elif changed:
                log.info("CameraPool: %s opens again, changed: %s", serial_number, ", ".join(changed))
                self._close(serial_number)
            cam = self._acquire(serial_number, **connect_kwargs)
            if hold and session is not None:
                self.use(serial_number, session)
            return cam, kept

    def _acquire(self, serial_number, **connect_kwargs):
        opened = {k: v for k, v in connect_kwargs.items() if k not in self.NOT_OPENING}
        ctype = connect_kwargs.pop("type", "d405") or "d405"
        cls = CAMERA_TYPES.get(ctype)
        if cls is None:
            raise ValueError(
                "unknown camera type %r (known: %s)" % (ctype, sorted(CAMERA_TYPES)))
        with self._lock:
            if serial_number in self._cameras:
                cam = self._cameras[serial_number]
                # Idempotent hit: the camera keeps its running connection,
                # but RUNTIME-applyable authored intent must still win —
                # a workspace's camera_cfg focus / wb / exposure / gain
                # cannot be silently ignored just because the GUI (or a
                # prior client, or this project's last launch) pooled the
                # camera first. Exposure and gain apply when the caller
                # STATES them: a number pins it, None is the camera's auto
                # (camera_cfg's explicit "auto"); a caller that leaves the
                # key out (the GUI's Add: serial only) leaves it as it is.
                # The other settings need the camera opened again: acquire.
                for key, method in (("focus", "focus_apply"),
                                    ("wb", "white_balance")):
                    cfg = connect_kwargs.get(key)
                    if cfg and hasattr(cam, method):
                        try:
                            getattr(cam, method)(cfg)
                        except Exception:
                            log.exception(
                                "CameraPool: applying %s to pooled %s failed",
                                key, serial_number)
                for key, pin, auto in (("exposure", "set_exposure", "auto_exposure"),
                                       ("gain", "set_gain", "auto_gain")):
                    if key not in connect_kwargs or not hasattr(cam, pin):
                        continue
                    value = connect_kwargs[key]
                    try:
                        if value is None:
                            getattr(cam, auto)(True)
                        else:
                            getattr(cam, pin)(value)
                    except Exception:
                        log.exception(
                            "CameraPool: applying %s=%r to pooled %s failed",
                            key, value, serial_number)
                return cam

            if (ctype == "hikrobot"
                    and connect_kwargs.get("acquisition") == "continuous"
                    and not any(connect_kwargs.get(k) is not None
                                for k in ("bandwidth", "packet_delay"))):
                # Hikrobot cameras capture ON DEMAND by default (the
                # driver software-triggers one frame per grab), so the
                # NIC is idle between captures and N cameras just fit.
                # Only a free-run stream ("acquisition": "continuous")
                # needs pacing: unpaced, ONE MV-CU060 fills a gigabit
                # link (951 Mbps measured) and the Pi 5 NIC drops
                # frames. 400 Mbps each fits two streaming cameras
                # (~8 fps each at 6 MP); more need a lower "bandwidth"
                # (Mbps) in the Add kwargs — 0 disables pacing.
                connect_kwargs["bandwidth"] = HIK_DEFAULT_BANDWIDTH_MBPS
            cam = cls()
            ok = cam.connect(serial_number=serial_number, **connect_kwargs)
            if not ok:
                # Carry the driver's own reason (in-use, not on USB, SDK
                # missing, ...) — a bare "connect failed" hides the fix.
                why = str(getattr(cam, "msg", "") or "")
                try:
                    cam.close()
                except Exception:
                    pass
                raise RuntimeError(
                    "camera connect failed for serial_number=%s%s"
                    % (serial_number, f" — {why}" if why else ""))

            self._cameras[serial_number] = cam
            self._opened[serial_number] = opened
            self._users[serial_number] = set()
            self._types[serial_number] = ctype
            self._executors[serial_number] = ThreadPoolExecutor(max_workers=1)

            # Self-healing reconnect loop. The camera SDK fires
            # ``on_hardware_available`` from its hotplug callback when our
            # USB serial reappears on the bus; AutoRecover.trigger() runs
            # cam.recover() with exponential backoff and surfaces attempt
            # counts via cam._set_state. Operator-initiated recoveries
            # (cmd handler) re-use the same loop — see _make_recoverable
            # below — so manual + automatic paths share one mechanism.
            recover = AutoRecover(
                recover_fn=cam.recover,
                set_status=cam._set_state,
                log_label=f"camera:{serial_number}",
            )
            cam.on_hardware_available(recover.trigger)
            self._recovers[serial_number] = recover

            if self._mqtt_enabled:
                try:
                    # Wrap the camera so MQTTDeviceAdapter's cmd handler
                    # routes recover() through the AutoRecover loop instead
                    # of running a single blocking attempt. Same operator
                    # UX as a hotplug-triggered recover.
                    publishable = _AutoRecoveringCamera(cam, recover)
                    adapter = MQTTDeviceAdapter(
                        publishable,
                        kind="camera",
                        critical=self._mqtt_critical,
                        meta={"serial_number": serial_number},
                        broker_host=self._mqtt_broker_host,
                        broker_port=self._mqtt_broker_port,
                    )
                    self._adapters[serial_number] = adapter
                except Exception:
                    # Adapter failure must NOT take down the pool — the
                    # camera itself is still usable for detection work.
                    log.exception(
                        "CameraPool: failed to attach MQTT adapter for %s; "
                        "camera will run without health publishing.",
                        serial_number,
                    )

            return cam

    def set_broker(self, host, port=1883):
        """Point device-state publishing at a (new) broker — the
        zero-config site-bus handshake: the workspace tells this unit
        "publish to my bus". Rebuilds the adapter of every held
        camera; future acquires use the new broker automatically."""
        with self._lock:
            if (host, int(port)) == (self._mqtt_broker_host, self._mqtt_broker_port):
                return
            self._mqtt_broker_host, self._mqtt_broker_port = host, int(port)
            if not self._mqtt_enabled:
                return
            for sn, cam in self._cameras.items():
                old_adapter = self._adapters.pop(sn, None)
                if old_adapter is not None:
                    try:
                        old_adapter.close()
                    except Exception:
                        pass
                try:
                    publishable = _AutoRecoveringCamera(cam, self._recovers.get(sn))
                    self._adapters[sn] = MQTTDeviceAdapter(
                        publishable,
                        kind="camera",
                        critical=self._mqtt_critical,
                        meta={"serial_number": sn},
                        broker_host=host,
                        broker_port=int(port),
                    )
                except Exception:
                    log.exception(
                        "CameraPool: failed to re-point MQTT adapter for %s", sn)
            log.info("CameraPool: device bus -> %s:%s", host, port)

    def release(self, serial_number):
        with self._opening:
            self._close(serial_number)

    def _close(self, serial_number):
        with self._lock:
            if serial_number not in self._cameras:
                return
            cam = self._cameras.pop(serial_number)
            self._opened.pop(serial_number, None)
            self._users.pop(serial_number, None)
            self._types.pop(serial_number, None)
            self._recording.pop(serial_number, None)
            executor = self._executors.pop(serial_number, None)
            adapter = self._adapters.pop(serial_number, None)
            recover = self._recovers.pop(serial_number, None)

        if recover is not None:
            try:
                recover.stop()
            except Exception:
                log.exception("CameraPool: recover.stop() failed for %s",
                              serial_number)
        if adapter is not None:
            try:
                adapter.close()
            except Exception:
                log.exception("CameraPool: adapter.close() failed for %s",
                              serial_number)
        if executor is not None:
            executor.shutdown(wait=True)
        try:
            cam.close()
        except Exception:
            pass

    def get(self, serial_number):
        with self._lock:
            return self._cameras.get(serial_number)

    # ── Continuous cameras (camera/history.py) ──────────────────────────
    # A pooled camera outlives the client that added it; its history must
    # not: it is memory, and on some cameras work. So it runs while at
    # least one client that asked for it is connected. Both are called on
    # the camera's own executor, one at a time.

    def record(self, serial_number, session, history_s, fps):
        """``session`` wants this camera continuous. Asked again, or by a
        second client: the newest values apply."""
        cam = self.get(serial_number)
        if cam is None:
            raise ValueError("camera not found: %s" % serial_number)
        cam.record(history_s, fps)
        with self._lock:
            self._recording.setdefault(serial_number, set()).add(session)

    def record_stop(self, serial_number, session):
        with self._lock:
            sessions = self._recording.get(serial_number, set())
            sessions.discard(session)
            cam = None if sessions else self._cameras.get(serial_number)
        if cam is not None:
            cam.record_stop()

    def executor(self, serial_number):
        with self._lock:
            return self._executors.get(serial_number)

    def list_pool_keys(self):
        with self._lock:
            return list(self._cameras.keys())

    def shutdown(self):
        with self._lock:
            serials = list(self._cameras.keys())
            cams = dict(self._cameras)
            execs = dict(self._executors)
            adapters = dict(self._adapters)
            recovers = dict(self._recovers)
            self._cameras.clear()
            self._opened.clear()
            self._users.clear()
            self._executors.clear()
            self._adapters.clear()
            self._recovers.clear()

        for recover in recovers.values():
            try:
                recover.stop()
            except Exception:
                pass
        for adapter in adapters.values():
            try:
                adapter.close()
            except Exception:
                pass
        for e in execs.values():
            e.shutdown(wait=True)
        for serial_number in serials:
            try:
                cams[serial_number].close()
            except Exception:
                pass


class RobotPool(object):
    """
    Ref-counted pool of dorna2.Dorna instances keyed by host (IP).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._robots = {}   # host -> Dorna
        self._refs = {}     # host -> int
        self._info = {}     # host -> {"port": int, "model": str}

    def acquire(self, host, port=443, timeout=5, model="dorna_ta", config=None):
        with self._lock:
            if host in self._robots:
                self._refs[host] += 1
                return self._robots[host]

            robot = Dorna(config=config, model=model)
            ok = robot.connect(host=host, port=port, timeout=timeout)
            if not ok:
                try:
                    robot.close()
                except Exception:
                    pass
                raise RuntimeError("robot connect failed for host=%s" % host)

            self._robots[host] = robot
            self._refs[host] = 1
            self._info[host] = {"port": port, "model": model}
            return robot

    def release(self, host):
        with self._lock:
            if host not in self._robots:
                return
            self._refs[host] -= 1
            if self._refs[host] > 0:
                return
            robot = self._robots.pop(host)
            self._refs.pop(host, None)
            self._info.pop(host, None)

        try:
            robot.close()
        except Exception:
            pass

    def get(self, host):
        with self._lock:
            return self._robots.get(host)

    def shutdown(self):
        with self._lock:
            robots = dict(self._robots)
            self._robots.clear()
            self._refs.clear()
        for r in robots.values():
            try:
                r.close()
            except Exception:
                pass
