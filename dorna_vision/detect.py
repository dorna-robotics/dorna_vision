from dorna_vision.visual import *
from dorna_vision.find import *
from dorna_vision.ai import *
# `_color_for_class` is private (leading underscore), so `import *` above skips
# it — import it explicitly since _color_for() relies on it.
from dorna_vision.ai import _color_for_class
from dorna_vision.util import *
from dorna_vision.draw import *
from dorna_vision.pose import *
from dorna_vision.limit import *
from dorna_vision.sort import *
from dorna2 import pose as dorna_pose

import json
import time
import cv2 as cv
import os
import threading
import numpy as np

from dorna2 import Kinematic

from dorna_vision import ownership


def _write_owned(path, img):
    """A saved image, owned like its folder (dorna_vision/ownership.py)."""
    cv.imwrite(path, img)
    ownership.own(path)


class _Intrinsics(object):
    """Minimal intrinsics shim carrying just the fields camera.pixel() reads
    (fx, fy, ppx, ppy, coeffs), built from a camera matrix K and distortion D.
    Lets box_to_corners project against caller-supplied K/D without a live
    feed or a pyrealsense2 rs.intrinsics object."""
    __slots__ = ("fx", "fy", "ppx", "ppy", "coeffs")

    def __init__(self, K, D):
        self.fx = float(K[0][0])
        self.fy = float(K[1][1])
        self.ppx = float(K[0][2])
        self.ppy = float(K[1][2])
        d = list(D) + [0.0] * 5
        self.coeffs = [float(d[0]), float(d[1]), float(d[2]), float(d[3]), float(d[4])]


class Detection(object):
    """docstring for Detect"""
    def __init__(self,
            camera=None,
            robot=None,
            camera_mount="dorna_ta_j4_1",
            base_in_world=[0, 0, 0, 0, 0, 0],
            feed="color_img",
            rot= 0, 
            intensity={"a":1.0, "b":0},
            color={"low_hsv":[0, 0, 0], "high_hsv":[255, 255, 255], "inv":0},
            roi={"corners": [], "inv": 0, "crop": 0},
            detection={},
            limit = {#"area":[], "aspect_ratio":[], "inv":0,
                     #"xyz":{"x":[], "y":[], "z":[], "inv":0},
                     #"bb":{"area":[], "aspect_ratio":[], "inv":0},
                     #"center":{"width":[], "height":[], "inv":0},
                     # rvec/tvec limits no longer live in `limit`; call
                     # detection.filter_rvec(...) / filter_tvec(...) on
                     # the result list instead.
                     },
            # 6D pose used to be a stage configured here as `pose`.
            # Moved to opt-in helpers: detection.pose_plane(...) /
            # pose_kp(...) called after run() on the result you want.
            sort={"cmd": None, "max_det":100}, # {"cmd":"conf", "ascending":False, "max_det":100}, {"cmd":"pxl", "pxl":[w,h], "ascending":True, "max_det":100}, {"cmd":"xyz", "xyz":[x,y,z], "ascending":True, "max_det":100}
            # save_img / save_img_roi save on THIS machine (_save_path: a
            # relative path is relative to files_root — the vision server's
            # captures folder); client_save_img / client_save_img_roi take
            # the same values but the file is written on the computer that
            # owns the detection — the frame goes there through ``push_fn``
            # (the vision server). Off unless set; a Detection without
            # push_fn ignores the client_ keys.
            display={"label":0, "save_img":0, "save_img_roi":0,
                     "client_save_img":0, "client_save_img_roi":0, "client_save_log":0},
            # Per-detection focus pin (cameras with a focus surface — uEye
            # XS). Applied at CAPTURE time, before the grab, e.g.
            # {"mode": "manual", "position": 164}. None = leave the camera
            # focus wherever it is. Tune the position once with the GUI's
            # region-focus, then pin it here.
            focus=None,
            # Aligned frame averaging (noise ↓ ~√N, deterministic — no AI
            # enhancement). 1 = off (single grab, default). N>1 grabs N
            # color frames, registers each to the first by sub-pixel
            # translation (phase correlation — absorbs servo/PID jitter)
            # and averages. Frames whose shift exceeds AVG_MAX_SHIFT_PX
            # are dropped: that is real motion, not jitter. Depth/IR stay
            # single-frame.
            frames_avg=1,
            **kwargs
        ):
        super(Detection, self).__init__()
        
        self.camera = camera
        self.robot = robot
        self.camera_mount_label = camera_mount
        self.camera_mount = self.set_camera_mount(camera_mount)
        # `frame` was renamed to `base_in_world` with inverted semantics (you
        # now pass the pose you know — the chain root in world — not its
        # inverse). Reject the old key loudly so stale configs can't silently
        # misbehave.
        if "frame" in kwargs:
            raise TypeError(
                "unknown parameter 'frame' — it was renamed to 'base_in_world'. "
                "Pass the chain-root pose in world coords directly (no inversion "
                "needed); base_in_world=[0,0,0,0,0,0] reproduces the old default."
            )
        self.base_in_world = base_in_world
        self.feed = feed
        self.rot = rot
        self.intensity = intensity
        self.color = color
        self.roi = roi
        self.detection = detection
        self.limit = limit
        self.sort = sort
        self.display = display
        self.focus = focus
        self.frames_avg = max(1, int(frames_avg))
        self.kwargs = kwargs

        # retval
        self.retval = self.init_retval()

        # ONE RUN AT A TIME, per detection.
        # run() is a pipeline over this object's own state: it setattr's
        # the kwargs it was called with, replaces self.retval, rewrites
        # self.camera_data and self.frame_mat_inv, and reads them back
        # as it goes. Two runs on the same Detection interleave those
        # writes and each returns the other's half-built result — one
        # disc in the frame came back as six. The server answers every
        # websocket call on a thread-pool worker and the playground
        # re-runs on each slider tweak, so overlap is routine, not a
        # corner case. The lock lives HERE, with the state it protects,
        # so a script calling run() from two threads is safe too.
        self._run_lock = threading.RLock()

        # thread list
        self.thread_list = []

        # Client-save sink — set by the owner (the vision server's session)
        # to receive this run's frames for display.client_save_img /
        # client_save_img_roi: push_fn(type, img, timestamp, target).
        # Called on the run thread, so it must only queue — the encode and
        # the send happen elsewhere.
        self.push_fn = None

        # Where display.save_img / save_img_roi (and the vlm log, written
        # here when there is no push_fn) put a RELATIVE path — set by the
        # owner: the vision server's session sets its captures folder, so a
        # detection's saves appear in the Files page. None: the current
        # folder, as any Python path (a notebook).
        self.files_root = None

        # camera data
        self.camera_data = None

        # img
        self.img = np.zeros((10, 10), dtype=np.uint8)

        # kinematic
        self.kinematic = Kinematic()

        # ML detection
        if "cmd" in self.detection and self.detection["cmd"] == "cls":
            self.init_cls(self.detection["path"])
        if "cmd" in self.detection and self.detection["cmd"] == "od":
            self.init_od(self.detection["path"])
        if "cmd" in self.detection and self.detection["cmd"] == "seg":
            self.init_seg(self.detection["path"])
        if "cmd" in self.detection and self.detection["cmd"] == "rod":
            self.init_rod(self.detection["path"])
        if "cmd" in self.detection and self.detection["cmd"] == "anom":
            self.init_anom(self.detection["path"])
        if "cmd" in self.detection and self.detection["cmd"] == "kp":
            self.init_kp(self.detection["path"])
        elif "cmd" in self.detection and self.detection["cmd"] == "ocr":
            self.init_ocr()
        if "cmd" in self.detection and self.detection["cmd"] == "vlm":
            self.init_vlm()
        if "cmd" in self.detection and self.detection["cmd"] == "foreign_object":
            self.init_foreign_object()
        if "cmd" in self.detection and self.detection["cmd"] == "hand":
            self.hand = HAND()          # the unit's built-in model


    def set_camera_mount(self, camera_mount):
        retval = {"ej": [0, 0, 0, 0, 0, 0, 0, 0]}
        if self.robot is None:
            pass
        elif type(camera_mount) == dict and "type" in camera_mount and "T" in camera_mount and "ej" in camera_mount:
            retval = {
                "type": camera_mount["type"],
                "T": dorna_pose.xyzabc_to_T(np.array(camera_mount["T"])),
                "ej": camera_mount["ej"]
            }
        elif type(camera_mount) == str:
            for i in range(len(self.robot.config["camera_mount"])):
                if self.robot.config["camera_mount"][i]["type"] == camera_mount:
                    tmp =dict(self.robot.config["camera_mount"][i])
                    retval = {
                        "type": tmp["type"],
                        "T": dorna_pose.xyzabc_to_T(np.array(tmp["T"])),
                        "ej": tmp["ej"]
                    }
                    break

        return retval

            

    def init_kp(self, path):
        self.kp = KP(path)


    def init_cls(self, path):
        self.cls = CLS(path)


    def init_od(self, path):
        self.od = OD(path)


    def init_seg(self, path):
        self.seg = SEG(path)


    def init_rod(self, path):
        self.rod = ROD(path)


    def init_anom(self, path):
        self.anom = ANOM(path)


    def init_ocr(self):
        self.ocr = OCR()

    def init_foreign_object(self):
        # the unit's built-in model; the reference frame (at the model's
        # scale) is set by a run with reference=True and kept until the next
        self.foreign_object = FOREIGN_OBJECT()
        self._fo_reference = None
        self._fo_reference_roi = None     # the ROI the model's reference was set through

    # ── VLM (docs/vision-guide.md §9) ────────────────────────────────
    # ``detection = {"cmd": "vlm", model: {name, backend, thinking}, output,
    # labels, schema, prompt, references, image_size, timeout_s}`` — final
    # (config file merged, references as {"b64"} / {"server"}), plus
    # ``log_name`` (the detection's name) from the session. Its log is
    # display.client_save_log. Parsed once
    # (dorna_vision.vlm); the public ``detection`` keeps only what
    # identifies it. The key arrives through set_vlm_key and stays private
    # (``_vlm_key``) — the generic proxy refuses ``_`` names, so it can be
    # set but never read back.

    def init_vlm(self):
        from dorna_vision import vlm
        name = self.detection.get("log_name") or "vlm"
        p = vlm.load_preset(self.detection, name)
        self._vlm_preset = p
        self._vlm_backend = vlm.get_backend(p.backend)
        self._vlm_key = None
        self.detection = {"cmd": "vlm", "hash": p.hash,
                          "model": {"name": p.model, "backend": p.backend, "thinking": p.thinking},
                          "output": p.output, "labels": list(p.labels), "schema": p.schema,
                          "references": len(p.references)}

    def set_vlm_key(self, key):
        """The provider key for this detection — held privately, never
        returned, logged or written."""
        self._vlm_key = str(key) if key else None
        return True

    def _vlm_image(self, arg):
        """One image argument from a call (a ``data`` list entry, a per-call reference image)."""
        from dorna_vision import vlm
        return vlm.read_image(arg)

    def _vlm_run_images(self, images, references=None, prompt=None, **kwargs):
        """run(data=[...]): judge these images, several views of ONE part,
        as given — no camera, no ROI (the config's roi is for the frame
        a camera run captures)."""
        imgs = [self._vlm_image(v) for v in images]
        if not imgs:
            raise ValueError("data is an empty list — give at least one image")
        ts = time.time()
        vs = [{"img": im, "offset": (0, 0)} for im in imgs]
        entries = self._vlm_answer(vs, references, prompt, ts)
        self.retval = {"all": list(entries), "valid": list(entries),
                       "camera_data": {"timestamp": ts}, "frame_mat_inv": None}
        return list(entries)

    def _vlm_answer(self, views, references, prompt, ts):
        # ``references`` / ``prompt`` given with the call REPLACE the config's
        # for this call — the config rule (a key given wins, a list replaces
        # whole), not an addition. Not given (None) = the config's.
        import json as _json
        from dorna_vision import vlm
        p = self._vlm_preset
        if not self._vlm_key:                       # misconfiguration, not a model failure
            raise ValueError("no key for this detection — its config gives key, "
                             "or key_path: a file holding just the key")
        jpegs = [vlm.encode_image(v["img"], p.image_size) for v in views]
        if prompt is None:
            text = p.prompt
        elif isinstance(prompt, str) and prompt.strip():
            text = prompt
        else:
            raise ValueError("prompt must be text (leave it out to use the config's)")
        if references is None:
            refs = [(r.label, r.note, r.jpeg) for r in p.references]
            extras = []                             # nothing new to log — the config's are on disk
        else:
            if not isinstance(references, list):
                raise ValueError("references must be a list of {image, label, note} ([] for none)")
            refs = []
            for i, r in enumerate(references):
                if not isinstance(r, dict) or set(r) != {"image", "label", "note"}:
                    raise ValueError(f"references[{i}] is {{image, label, note}}")
                refs.append((str(r["label"]), str(r["note"]),
                             vlm.encode_image(self._vlm_image(r["image"]), p.image_size)))
            extras = refs
        t0 = time.perf_counter()
        out, entries, error = None, [], None
        try:
            out = self._vlm_backend.answer(p, jpegs, refs, text, self._vlm_key)
            meta = [{"shape": v["img"].shape[:2], "offset": v["offset"]} for v in views]
            entries = vlm.to_entries(p, out["answer"], meta, ts)
        except vlm.VlmError as ex:
            # No usable answer (provider down, timed out, answer cut off or
            # outside the labels): an EMPTY result, like a frame with nothing
            # in it — what every detection returns when it has nothing. The
            # reason goes to the server log and the client log, never into a
            # guessed entry. Misconfiguration and bad arguments still raise.
            error = str(ex)
            print(f"[vlm] {p.name}: no usable answer — {error}", flush=True)
        latency = int((time.perf_counter() - t0) * 1000)
        info = {"model": out["model"] if out else None, "backend": p.backend,
                "latency_ms": latency, **((out or {}).get("usage") or {})}
        for e in entries:
            e["vlm"] = info
        # client_save_log — every call's views, its own references (when given) and answer, on the
        # CLIENT (the computer that added the detection) through the same
        # push the client_save_img keys use; a Detection with no push_fn
        # (a notebook, no server) writes them itself.
        # display.client_save_log: False (off) | True -> "output/" | a folder,
        # on the computer that added the detection — the client_save_img rule.
        v = (self.display or {}).get("client_save_log")
        target = None if not v else ("output/" if v is True or v == 1 else str(v))
        if target and not target.endswith(("/", "\\")):
            target += "/"
        if target:
            stem = target + str(int(ts * 1000))
            files = [(f"{stem}_view{k}.jpg", j) for k, j in enumerate(jpegs, 1)]
            files += [(f"{stem}_ref{k}.jpg", e[2]) for k, e in enumerate(extras, 1)]
            record = {"name": p.name, "timestamp": ts, "model": info["model"],
                      "backend": p.backend, "output": p.output, "prompt": text,
                      "references": [{"label": r[0], "note": r[1]} for r in refs],
                      "references_from": "config" if references is None else "call",
                      "views": len(jpegs), "answer": out["answer"] if out else None,
                      "error": error, "entries": entries, "usage": info}
            files.append((stem + ".json", _json.dumps(record, indent=1, default=str).encode()))
            for path, data in files:
                try:
                    if self.push_fn is not None:
                        self.push_fn("vlm_log", data, ts, path)
                    else:
                        path = self._resolve(path)
                        ownership.makedirs(os.path.dirname(path))
                        with open(path, "wb") as fh:
                            fh.write(data)
                        ownership.own(path)
                except Exception:
                    import traceback
                    traceback.print_exc()           # a log problem never fails the run
        return entries


    def _resolve(self, path):
        """A path this Detection writes on THIS machine: ~ expanded; a relative
        one joined to files_root (the server's captures folder), or kept
        relative to the current folder when there is none."""
        path = os.path.expanduser(str(path))
        if self.files_root is not None and not os.path.isabs(path):
            path = os.path.join(self.files_root, path)
        return path

    def _save_path(self, value, prefix, timestamp):
        """Where display.save_img (prefix "") / save_img_roi ("roi_") writes
        this run's image — its folder made, owned like the folder it is in:
          True / 1           output/<prefix><timestamp>.jpg
          "folder/" or a dir  <prefix><timestamp>.jpg inside it
          anything else       that file, overwritten every run
        Relative to files_root (_resolve)."""
        name = prefix + str(int(timestamp)) + ".jpg"
        if not isinstance(value, str):
            return os.path.join(ownership.makedirs(self._resolve("output")), name)
        path = self._resolve(value)
        if value.endswith(("/", os.sep)) or os.path.isdir(path):
            return os.path.join(ownership.makedirs(path), name)
        ownership.makedirs(os.path.dirname(os.path.abspath(path)))
        return path

    def threshold(self):
        """
        Trained anomaly threshold for the loaded ANOM model. Used by the
        playground to prefill the threshold slider with a sensible default
        — anomaly scores have no natural [0, 1] bound, so without this the
        user is just guessing. Returns None for non-ANOM cmds.
        """
        cmd = (self.detection or {}).get("cmd")
        if cmd == "anom" and getattr(self, "anom", None):
            v = getattr(self.anom, "threshold", None)
            return float(v) if v is not None else None
        return None


    def classes(self):
        """
        Return the list of class names known to whichever ML model is
        loaded for the current detection cmd. Used by the playground to
        pre-fill the per-method `cls` filter field after Initialize, so
        users see which classes are available rather than guessing them.

        Returns an empty list when no ML model is loaded (or when the
        current cmd is a non-ML detector like cnt / poly / aruco / ocr).

        NOTE: not named `cls()` because `self.cls` is already used as the
        CLS classifier instance set by init_cls — that instance attribute
        shadows class methods in Python, so the proxy call would end up
        invoking the classifier's inference instead.
        """
        cmd = (self.detection or {}).get("cmd")
        model = getattr(self, cmd, None) if cmd in ML_CMDS else None
        if model is None:
            return []
        return [name for name in model.cls if name is not None]   # None: a slot the model does not use


    # ── aligned frame averaging ─────────────────────────────────────
    AVG_REG_SCALE = 2        # registration at 1/2 res: sub-pixel accuracy at full
                             # res stays ~0.1-0.2 px; 1/4 was measurably blurring edges
    AVG_MAX_SHIFT_PX = 8.0   # full-res px; a larger shift is real motion → drop frame

    def _aligned_mean(self, ref, n_extra):
        """Average ``n_extra`` fresh color frames onto ``ref``.

        Each frame is registered to ``ref`` by pure translation (phase
        correlation on downscaled grayscale → sub-pixel warp), which is
        the servo-jitter model: the robot holds position under PID, so
        consecutive frames differ by a fraction-of-a-pixel drift, not
        rotation. Frames shifted beyond AVG_MAX_SHIFT_PX (or that fail
        to grab) are skipped — averaging never blocks a capture. Returns
        (mean_uint8, frames_kept).
        """
        h, w = ref.shape[:2]
        s = 1.0 / self.AVG_REG_SCALE
        ref_g = cv.cvtColor(ref, cv.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
        small_ref = cv.resize(ref_g, None, fx=s, fy=s).astype(np.float32)
        win = cv.createHanningWindow((small_ref.shape[1], small_ref.shape[0]), cv.CV_32F)
        acc = ref.astype(np.float32)
        kept = 1
        for _ in range(n_extra):
            try:
                frame = self.camera.get_all()[5]   # color_img
            except Exception:
                continue
            if frame is None or frame.shape != ref.shape:
                continue
            g = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            small = cv.resize(g, None, fx=s, fy=s).astype(np.float32)
            (dx, dy), _ = cv.phaseCorrelate(small_ref, small, win)
            dx *= self.AVG_REG_SCALE
            dy *= self.AVG_REG_SCALE
            if dx * dx + dy * dy > self.AVG_MAX_SHIFT_PX ** 2:
                continue
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            aligned = cv.warpAffine(frame, M, (w, h), flags=cv.INTER_CUBIC,
                                    borderMode=cv.BORDER_REPLICATE)
            acc += aligned.astype(np.float32)
            kept += 1
        return np.clip(acc / kept + 0.5, 0, 255).astype(np.uint8), kept

    def get_camera_data(self, data=None, camera_in_world=None, focus=None, frames_avg=None):
        self.camera_data = {key:None for key in ["depth_frame", "ir_frame", "color_frame", "depth_img", "ir_img", "color_img", "depth_int", "frames", "joint", "K", "D", "timestamp", "camera_in_world"]}

        if type(data) == str: # read from file
            data = cv.imread(data)
            self.camera_data[self.feed] = data
            self.camera_data["timestamp"] = time.time()
        
        elif type(data) == dict: # keep the current
            for k in data:
                self.camera_data[k] = data[k]
        
        else: # update
            # Per-call focus overrides (and becomes) the detection's pin —
            # same update semantics as roi. Applied BEFORE the grab so the
            # frame is taken at the requested lens position; a no-change
            # apply is a cheap no-op inside the driver.
            if focus is not None:
                self.focus = focus
            if self.focus and hasattr(self.camera, "focus_apply"):
                self.camera.focus_apply(self.focus)
            # Per-call frames_avg overrides (and becomes) the detection's
            # setting — same update semantics as focus. 1 = off.
            if frames_avg is not None:
                self.frames_avg = max(1, int(frames_avg))
            joint = None
            depth_frame, ir_frame, color_frame, depth_img, ir_img, color_img, depth_int, frames, timestamp = self.camera.get_all()
            if self.frames_avg > 1 and color_img is not None:
                color_img, _kept = self._aligned_mean(color_img, self.frames_avg - 1)
            K = self.camera.camera_matrix(depth_int)
            D = self.camera.dist_coeffs(depth_int)
            try:
                joint = self.robot.joint()
                if "ej" in self.camera_mount:
                    for i in range(min(len(self.camera_mount["ej"]), len(joint))):
                        joint[i] += self.camera_mount["ej"][i]

            except Exception as ex:
                pass
            self.camera_data = {
                "depth_frame": depth_frame,
                "ir_frame": ir_frame,
                "color_frame": color_frame,
                "depth_img": depth_img,
                "ir_img": ir_img,
                "color_img": color_img,
                "depth_int": depth_int,
                "frames": frames,
                "joint": joint,
                "timestamp": timestamp,
                "K": K,
                "D": D
            }
        # Per-capture lens pose in world (xyzabc, rotation-vector abc),
        # stated by the caller — the workspace is the kinematic
        # authority. Overrides base_in_world/robot in run(). Snapshot
        # semantics: the pose belongs to THIS frame.
        if camera_in_world is not None:
            self.camera_data["camera_in_world"] = [float(v) for v in camera_in_world]
        return self.camera_data


    def pixel_to_xyz(self, pxl):
        h, w, _ =self.camera_data["depth_img"].shape
        try:
            
            # rot
            if self.rot == 90:
                _pxl = [h-1-pxl[1], pxl[0]]
            elif self.rot == 180:
                _pxl = [w-1-pxl[0], h-1-pxl[1]]
            elif self.rot == 270:
                _pxl = [pxl[1], w-1-pxl[0]]
            else:
                _pxl = [pxl[0], pxl[1]]

            # xyz_target_2_cam
            xyz_target_to_cam = self.camera.xyz(_pxl, self.camera_data["depth_frame"], self.camera_data["depth_int"])[0].tolist()
            T_target_to_cam = np.array(dorna_pose.xyzabc_to_T(np.concatenate((np.array(xyz_target_to_cam), np.array([0, 0, 0])))))
            
            # apply frame
            T_target_to_frame = np.matmul(self.frame_mat_inv, T_target_to_cam)
            xyz_target_to_frame = dorna_pose.T_to_xyzabc(T_target_to_frame)
            xyz = xyz_target_to_frame[0:3]
            
        except:
            xyz = [0, 0, 0]
        return xyz


    def xyz_to_pixel(self, xyz):
        """
        Given a 3D point in your “frame” coords, return the [u,v] pixel in the unrotated image.
        """
        try:
            # 1) Build transform from frame → camera (same as before)
            xyzabc = np.hstack((xyz, [0.0, 0.0, 0.0]))
            T_tgt_to_frame = np.array(dorna_pose.xyzabc_to_T(xyzabc))
            frame_mat    = np.linalg.inv(self.frame_mat_inv)
            T_tgt_to_cam = frame_mat @ T_tgt_to_frame
            xyz_cam      = dorna_pose.T_to_xyzabc(T_tgt_to_cam)[:3]

            # 2) Project with your pure function
            u, v = self.camera.pixel(xyz_cam, self.camera_data["depth_int"])

            # 3) Compensate for any image rotation. Take the dimensions
            # from whichever image this frame actually HAS — a color-only
            # camera (uEye XS) carries no depth_img, and reading it here
            # made the bare except below return [0,0] for EVERY point:
            # box ROIs silently collapsed to a dot in the corner.
            img = next((self.camera_data.get(k)
                        for k in ("depth_img", "color_img", "ir_img")
                        if self.camera_data.get(k) is not None), None)
            if img is not None:
                h, w = img.shape[:2]
            else:
                i = self.camera_data["depth_int"]
                w, h = int(i.width), int(i.height)
            if   self.rot ==  90: pxl = [h - 1 - int(round(v)), int(round(u))]
            elif self.rot == 180: pxl = [w - 1 - int(round(u)), h - 1 - int(round(v))]
            elif self.rot == 270: pxl = [int(round(v)), w - 1 - int(round(u))]
            else:                 pxl = [int(round(u)),     int(round(v))]
        except:
            pxl = [0, 0]
        return pxl


    def box_to_corners(self, box, K=None, D=None):
        """
        Project a 3D box to its outer ROI polygon.

        box : [x, y, z, a, b, c, w, d, h]
            (x, y, z)   center of the box's BOTTOM plane. Interpreted in the
                        WORLD frame defined by `base_in_world` (the same frame
                        xyz_to_pixel reports in): with a robot set (j4 mount +
                        joints) the moving lens composes on top of base_in_world
                        via the kinematic chain; with a fixed camera the world
                        frame is base_in_world itself. Default
                        base_in_world=[0,0,0,0,0,0] => world == camera/base.
            (a, b, c)   orientation of the box — rotation VECTOR (axis-angle,
                        degrees), the dorna2.pose.xyzabc_to_T convention
                        (NOT Euler angles)
            w, d, h     extents along the box's LOCAL X (width), Y (depth) and
                        Z (height) axes.
                        h > 0 : box rises from the bottom plane (sits on floor),
                                local Z spans [0, +h]
                        h < 0 : box hangs below the bottom plane (on ceiling),
                                local Z spans [h, 0]

        K, D : optional
            Supply your own camera matrix K (3x3) and distortion D to project
            against, instead of the live feed's intrinsics. Both are required
            together; the prior camera_data intrinsics are restored afterwards
            so a concurrent live feed is left untouched. When omitted, the
            intrinsics currently in camera_data (set by the last run()) are
            used.

        Returns the convex hull of the 8 projected corners as a list of [u, v]
        pixels in the unrotated image — ready to use as ROI `corners`.
        """
        x, y, z, a, b, c, w, d, h = box

        # 8 corners in the box's local frame. X/Y centered on the bottom-plane
        # center; Z runs 0 -> h (sign of h picks floor vs. ceiling).
        xs, ys, zs = [-w / 2.0, w / 2.0], [-d / 2.0, d / 2.0], [0.0, h]
        local = np.array([[lx, ly, lz, 1.0]
                          for lx in xs for ly in ys for lz in zs], dtype=float)

        # local -> user frame
        T = np.array(dorna_pose.xyzabc_to_T([x, y, z, a, b, c]))
        corners_frame = (T @ local.T).T[:, :3]

        # Optionally project against caller-supplied K/D instead of the live
        # feed's intrinsics. camera.pixel() reads only fx/fy/ppx/ppy/coeffs,
        # so a light shim object is enough — no rs.intrinsics needed. Swap it
        # into camera_data for the projection, then restore.
        swapped = K is not None and D is not None
        if swapped:
            saved = self.camera_data
            merged = dict(self.camera_data) if self.camera_data else {}
            merged["depth_int"] = _Intrinsics(K, D)
            self.camera_data = merged
        try:
            # project every corner to a pixel (uses K/D via xyz_to_pixel)
            pxls = np.array([self.xyz_to_pixel(p.tolist()) for p in corners_frame],
                            dtype=np.int32)
        finally:
            if swapped:
                self.camera_data = saved

        # outer silhouette = convex hull of all 8 projected points
        hull = cv.convexHull(pxls).reshape(-1, 2)
        return hull.tolist()


    def xyz(self, pxl):
        return self.pixel_to_xyz(pxl)


    def pixel(self, xyz):
        return self.xyz_to_pixel(xyz)


    def init_retval(self):
        return {"all":[], "valid":[], "camera_data": None, "frame_mat_inv": None}


    def run(self, data=None, **kwargs):
        # `frame` was renamed to `base_in_world` — reject it loudly here too,
        # since run() silently ignores unknown keys (hasattr guard below).
        if "frame" in kwargs:
            raise TypeError(
                "unknown parameter 'frame' — it was renamed to 'base_in_world'."
            )
        with self._run_lock:
            if isinstance(data, (list, tuple)):
                # several images in one call = several views of ONE part; only a
                # vlm detection judges a set, every other detection runs one frame
                if (self.detection or {}).get("cmd") != "vlm":
                    raise TypeError("data is one image for this detection — a list of images "
                                    "(several views of one part) is for vlm detections")
                return self._vlm_run_images(list(data), **kwargs)
            return self._run(data=data, **kwargs)

    def run_photo(self, img, t, scale, roi=None, optics=None):
        """Run on a photo already taken: ``img`` at ``scale`` of the
        camera's size (1, 0.5, 0.25), taken at ``t``. ``roi`` (default the
        detection's own) and every result are in the camera's own pixels.
        The camera is not touched. ``optics``: ``K``, ``D`` and
        ``camera_in_world`` of the photo, for a cmd that measures (cam_fit;
        at scale 1, K is the full photo's). -> (the results, the outlines of what was
        looked at: ROI.outlines)"""
        def sized(v, by):                       # a point, a polygon, or several
            return float(v) * by if np.ndim(v) == 0 else [sized(x, by) for x in v]
        with self._run_lock:
            own = self.roi
            area = dict(own if roi is None else roi)
            for key in ("corners", "exclude"):
                if area.get(key):
                    area[key] = sized(area[key], scale)
            if area.get("offset"):
                area["offset"] = int(round(area["offset"] * scale))
            try:
                self.roi = area
                valid = self._run(data={self.feed: img, "timestamp": t, **(optics or {})})
            finally:
                self.roi = own
            for r in valid:
                for key in ("center", "corners", "polygon"):
                    if key in r:
                        r[key] = sized(r[key], 1 / scale)
            return valid, sized(self.looked_at.outlines(), 1 / scale)

    def _run(self, data=None, **kwargs):
        # return
        self.retval = self.init_retval()
        retval = []
        try:
            # assign the new value
            for key, value in kwargs.items():
                # Check if the attribute already exists in the class
                if hasattr(self, key):
                    setattr(self, key, value)

            # update camera_data
            camera_data = self.get_camera_data(data)
            feed_img = camera_data.get(self.feed)
            if feed_img is None:
                # The selected feed is empty — either the channel wasn't
                # subscribed at connect() (e.g. feed='ir_img' on a color+depth
                # camera) or this frame grab returned nothing. Fail with a
                # message that names the feed instead of a bare NoneType error.
                available = [k for k in ("color_img", "depth_img", "ir_img")
                             if camera_data.get(k) is not None]
                raise ValueError(
                    "feed '%s' is empty (None). Available feeds this frame: %s. "
                    "Pick a feed whose channel was enabled at connect()."
                    % (self.feed, available or "none"))
            _img = feed_img

            # ori
            if self.rot != 0:
                _img = rotate_and_flip(_img, rotate=self.rot)
            
            # world transform
            # `base_in_world` is the pose of the root of the camera's transform
            # chain, in world/reference coords. frame_mat_inv holds the
            # world<-camera matrix so downstream `frame_mat_inv @ T_target_to_cam`
            # yields target-in-world.
            #   - No robot: the chain root IS the lens, so world<-camera = T_biw.
            #   - Robot set: the moving lens composes on top via the kinematic
            #     chain, so world<-camera = T_biw @ T_cam_to_base.
            # (The name frame_mat_inv is kept for its many downstream consumers;
            # it is no longer an inverse — it is the world matrix.)
            ciw = camera_data.get("camera_in_world") if isinstance(camera_data, dict) else None
            if ciw is not None:
                # The caller stated the LENS pose in world for this frame:
                # the chain root IS the lens. Overrides base_in_world and
                # any robot chain — one kinematic authority per frame.
                self.frame_mat_inv = np.array(dorna_pose.xyzabc_to_T(np.array(ciw)))
            else:
                self.frame_mat_inv = np.array(dorna_pose.xyzabc_to_T(np.array(self.base_in_world)))
            if ciw is None and self.robot is not None and camera_data["joint"] is not None:
                joint = camera_data["joint"][0:6]
                if "type" in self.camera_mount and "T" in self.camera_mount and self.camera_mount["type"].startswith("dorna_ta_j4"):
                    T_camholder_to_base = self.robot.kinematic.Ti_r_world(i=5, joint=joint[0:6])
                    T_cam_to_camholder = np.matrix(self.camera_mount["T"])
                    T_cam_to_base = np.matmul(T_camholder_to_base, T_cam_to_camholder)
                    self.frame_mat_inv = np.matmul(self.frame_mat_inv, T_cam_to_base)

            # intensity
            # intensity() and ROI() never write to their image (each returns a new one, or —
            # intensity at its defaults — the same): _img may still be the camera's frame (canvas() below).
            img_intensity = intensity(_img, **self.intensity)

            # color
            img_adjust = color_mask(img_intensity, **self.color)
            height, width = img_adjust.shape[0:2]

            # The picture is drawn on (boxes, markers). While it is still the camera's frame (rot,
            # intensity and color at their defaults hand their input on) it is copied before the first
            # draw, never otherwise: the frame stays as captured (use_last, color_img), and a run that
            # draws nothing copies nothing. Nothing writes to the run's images after the run.
            def canvas():
                nonlocal img_adjust
                if np.may_share_memory(img_adjust, feed_img):
                    img_adjust = img_adjust.copy()
                return img_adjust

            # roi
            roi_kwargs = dict(self.roi)
            # ROI source is selected by KEY PRESENCE, and `corners` always wins:
            #   - "corners" key present  -> use corners as-is (even if []),
            #                               ignore box entirely.
            #   - else "box" key present -> project the box to corners, AFTER
            #                               frame_mat_inv (this frame's
            #                               joints/intrinsics) and BEFORE the
            #                               ROI is built, so detection runs once
            #                               on the boxed region.
            # `box` is consumed here and never reaches the ROI class (stays 2D).
            box = roi_kwargs.pop("box", None)
            if "corners" not in roi_kwargs and box is not None:
                roi_kwargs["corners"] = self.box_to_corners(box)
            _roi = self.looked_at = ROI(img_adjust, **roi_kwargs)
            img_roi = _roi.img

            # thr
            self.img_thr = np.zeros(img_roi.shape[:2], dtype=np.uint8)
            if "cmd" in self.detection:
                # detection
                if self.detection["cmd"] == "elp":
                    # [pxl, corners, (pxl, (major_axis, minor_axis), rot),...]
                    # the dent reads the image's own edge — the ROI before
                    # the colour mask (its hard cut is an edge of its own)
                    dent_img = ROI(img_intensity, **roi_kwargs).img if self.detection.get("dent") else None
                    result = ellipse(img_roi, dent_img=dent_img, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": self.detection["cmd"], "conf": r[3], "center": _roi.pxl_to_orig(r[0]),
                    "corners": [_roi.pxl_to_orig(x) for x in r[1]],
                    **({"sectors": r[4]} if r[4] is not None else {}),
                    **({"dent": r[5][0], "dent_at": r[5][1]} if r[5] is not None else {})} for r in result]

                if self.detection["cmd"] in ["poly", "cnt"]:
                    # thr
                    self.img_thr = binary_thr(img_roi, **self.detection)

                    # find contour: [[pxl, corners, cnt], ...]
                    result = contour(self.img_thr, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": self.detection["cmd"], "conf": 1, "center": _roi.pxl_to_orig(r[0]), 
                    "corners": [_roi.pxl_to_orig(x) for x in r[1]]} for r in result]

                elif self.detection["cmd"] == "barcode":
                    # [pxl, corners, (pxl, (major_axis, minor_axis), rot),...]
                    result = barcode(img_roi, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": r[1], "format": r[0], "conf": 1, "center": _roi.pxl_to_orig(r[3]), 
                    "corners": [_roi.pxl_to_orig(x) for x in r[2]]} for r in result]

                elif self.detection["cmd"] == "blob":
                    # The schema exposes `threshold` and `area` as range
                    # pairs (lo, hi) so the GUI can't put min > max. Split
                    # them back into the {min,max}Threshold / {min,max}Area
                    # kwargs that find.blob() (and OpenCV) actually expect.
                    blob_args = dict(self.detection)
                    thr_pair = blob_args.pop("threshold", None)
                    if isinstance(thr_pair, (list, tuple)) and len(thr_pair) == 2:
                        lo, hi = thr_pair
                        # OpenCV's SimpleBlobDetector defaults minRepeatability=2
                        # — it needs at least 2 distinct threshold steps to
                        # validate a blob. If the user collapses the range to
                        # a single value, push max up by 1 so we still produce
                        # results (and avoid the noisy "incompatible" warning).
                        if hi <= lo:
                            hi = lo + 1
                        blob_args["minThreshold"], blob_args["maxThreshold"] = lo, hi
                    area_pair = blob_args.pop("area", None)
                    if isinstance(area_pair, (list, tuple)) and len(area_pair) == 2:
                        blob_args["minArea"], blob_args["maxArea"] = area_pair
                    # [pxl, corners, (pxl, (major_axis, minor_axis), rot),...]
                    result = blob(img_roi, **blob_args)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": "blob", "conf": 1, "center": _roi.pxl_to_orig(r["center"]),
                    "corners": [_roi.pxl_to_orig(x) for x in r["corners"]]} for r in result]

                elif self.detection["cmd"] == "mser":
                    # Schema exposes `area` as a (lo, hi) range pair so the
                    # GUI can't put min > max — split it back into the
                    # min_area / max_area kwargs MSER expects.
                    mser_args = dict(self.detection)
                    area_pair = mser_args.pop("area", None)
                    if isinstance(area_pair, (list, tuple)) and len(area_pair) == 2:
                        mser_args["min_area"], mser_args["max_area"] = area_pair
                    result = mser(img_roi, **mser_args)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": "mser", "conf": 1, "center": _roi.pxl_to_orig(r["center"]),
                    "corners": [_roi.pxl_to_orig(x) for x in r["corners"]]} for r in result]

                elif self.detection["cmd"] == "ring":
                    # a band's two edges, read on the ROI before the colour
                    # mask (as elp's dent: a mask's cut is an edge of its own)
                    result = ring(ROI(img_intensity, **roi_kwargs).img, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": "ring", "conf": r["conf"],
                               "center": _roi.pxl_to_orig(r["center"]), "corners": [_roi.pxl_to_orig(x) for x in r["corners"]],
                               "edge": r["edge"], "rms": r["rms"]} for r in result]

                elif self.detection["cmd"] == "elp_fit":
                    # [pxl, corners, (pxl, (major_axis, minor_axis), rot),...]
                    result = elp_fit(img_roi, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": "elp_fit", "conf": 1, "center": _roi.pxl_to_orig(r["center"]),
                    "corners": [_roi.pxl_to_orig(x) for x in r["corners"]]} for r in result]


                elif self.detection["cmd"] == "aruco" and camera_data["K"] is not None:
                    try:
                        result = aruco(img_roi, camera_data["K"], camera_data["D"], **self.detection)
                        # build _retval  (FIX: stop indexing [0] on rvec/tvec/id)
                        _retval = [{
                            "timestamp": camera_data["timestamp"],
                            "cls": str(int(np.asarray(r[2][0]).item())),                              # CHANGED
                            "conf": 1,
                            "center": _roi.pxl_to_orig(r[0]),
                            "corners": [_roi.pxl_to_orig(x) for x in r[1]],
                            "rvec": dorna_pose.rvec_to_abc(r[2][2].flatten().tolist()),  # CHANGED
                            "tvec": r[2][3].flatten().tolist(),                              # CHANGED
                        } for r in result]
                        
                        # draw
                        draw_aruco(canvas(), np.array([r[2][0] for r in result]),
                                    np.array([[r["corners"] for r in _retval]], dtype=np.float32), 
                                    [r[2][2] for r in result], [r[2][3] for r in result], 
                                    camera_data["K"], camera_data["D"],
                                    self.detection["marker_length"])
                       
                        # add to retval
                        retval = _retval

                        # --- frame application (unchanged logic, but now r["tvec"]/r["rvec"] are clean 3-lists) ---
                        for r in retval:
                            T_target_to_cam = np.array(dorna_pose.xyzabc_to_T(np.array(r["tvec"] + r["rvec"])))
                            T_target_to_frame = self.frame_mat_inv @ T_target_to_cam
                            xyzabc = dorna_pose.T_to_xyzabc(T_target_to_frame)
                            r["tvec"], r["rvec"] = xyzabc[:3], xyzabc[3:]

                    except Exception as ex:
                        print("Exception: ", ex)
                        pass
                elif self.detection["cmd"] == "charuco" and camera_data["K"] is not None:
                    try:
                        # [[pxl, corners, (id, rvec, tvec)], ...]
                        result = charuco(img_roi, camera_data["K"], camera_data["D"], **self.detection)
                        if result:
                            retval =[{"timestamp": camera_data["timestamp"], "cls": "charuco", "conf": 1, "center": [0, 0],
                            "corners": [0, 0], "rvec": dorna_pose.rvec_to_abc(result[0].flatten().tolist()), "tvec": result[1].flatten().tolist(), "err": result[4]}]

                            # draw
                            if self.display and "label" in self.display and self.display["label"] >= 0:
                                draw_charuco(canvas(), result[2], result[3], self.detection["sqr_x"]*self.detection["sqr_length"], camera_data["K"], camera_data["D"], result[0], result[1])
                            # xyz_target_2_cam
                            for r in retval:
                                T_target_to_cam = dorna_pose.xyzabc_to_T(np.array(r["tvec"]+ r["rvec"]))

                                # apply frame
                                T_target_to_frame = np.matmul(self.frame_mat_inv, T_target_to_cam)
                                xyzabc_target_to_frame = dorna_pose.T_to_xyzabc(T_target_to_frame)
                                r["tvec"] = xyzabc_target_to_frame[0:3]
                                r["rvec"] = xyzabc_target_to_frame[3:6]
                    except Exception as ex:
                        pass
                elif self.detection["cmd"] == "ocr":
                    # Lazy-init: OCR's models are built in (the unit's
                    # engine's), so nothing is wired at __init__ time; they
                    # load on the first OCR run.
                    if not hasattr(self, "ocr") or self.ocr is None:
                        self.init_ocr()
                    result = self.ocr.ocr(img_roi, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": r[1][0], "conf": r[1][1], "center": _roi.pxl_to_orig([(sum([p[0] for p in r[0]])/len(r[0])), sum([p[1] for p in r[0]])/len(r[0])]), 
                    "corners": [_roi.pxl_to_orig(sublist) for sublist in r[0]]} for r in result]
                elif self.detection["cmd"] in ("od", "seg", "kp", "hand"):
                    # One result per object: its box as corners, and —
                    # seg — its outline as `polygon`, kp — its keypoints
                    # as `keypoints` [{cls (the keypoint's name), conf,
                    # center}], all in original-image pixels. A top-down
                    # KP (the Pi's) looks in one box: `bbox`, 4 corner
                    # points like the ROI's (empty: the whole image).
                    model = getattr(self, self.detection["cmd"])
                    prm = dict(self.detection)
                    bbox = prm.pop("bbox", None)
                    if self.detection["cmd"] == "kp" and model.top_down and bbox:
                        pts = [_roi.pxl_orig_to_roi(pxl) for pxl in bbox]
                        xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
                        prm["bbox"] = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
                    retval = []
                    for r in model(img_roi, **prm):
                        x, y, w, h = r.rect.x, r.rect.y, r.rect.w, r.rect.h
                        entry = {"timestamp": camera_data["timestamp"], "cls": r.cls, "conf": r.prob,
                                 "center": _roi.pxl_to_orig([x + w / 2, y + h / 2]),
                                 "corners": [_roi.pxl_to_orig(pxl) for pxl in [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]}
                        if self.detection["cmd"] == "seg":
                            entry["polygon"] = [_roi.pxl_to_orig(pxl) for pxl in r.polygon]
                        if self.detection["cmd"] == "kp":
                            entry["keypoints"] = [{"cls": k.name, "conf": k.conf, "center": _roi.pxl_to_orig([k.x, k.y])}
                                                  for k in r.keypoints]
                        retval.append(entry)
                elif self.detection["cmd"] == "rod":
                    # Rotated detection: corners come from the ROD class as
                    # the four (already rotated) rectangle vertices, and the
                    # center is `rect.cx, rect.cy` rather than a midpoint of
                    # an axis-aligned box. The corners themselves encode
                    # orientation — no separate `angle` field needed.
                    result = self.rod(img_roi, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": r.cls, "conf": r.prob,
                    "center": _roi.pxl_to_orig([r.rect.cx, r.rect.cy]),
                    "corners": [_roi.pxl_to_orig(pxl) for pxl in r.corners]} for r in result]
                elif self.detection["cmd"] == "anom":
                    # Anomaly: one verdict (pass/fail) per image. Same
                    # ROI-wide rectangle treatment as cls, with 25-px
                    # inset so the label drawn above the top edge stays
                    # inside the frame. No localization / hot-spots —
                    # anomaly is a one-class problem; per-pixel info is
                    # diagnostic and intentionally not surfaced here.
                    roi_height, roi_width = img_roi.shape[0:2]
                    result = self.anom(img_roi, **self.detection)
                    pad = 25
                    x0 = min(pad, max(0, roi_width  - 1))
                    y0 = min(pad, max(0, roi_height - 1))
                    x1 = max(0,  roi_width  - 1 - pad)
                    y1 = max(0,  roi_height - 1 - pad)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": result.cls, "conf": float(result.score),
                    "center": [int(width/2), int(height/2)],
                    "corners": [_roi.pxl_to_orig([x0, y0]),
                                _roi.pxl_to_orig([x1, y0]),
                                _roi.pxl_to_orig([x1, y1]),
                                _roi.pxl_to_orig([x0, y1])]}]
                elif self.detection["cmd"] == "cls":
                    roi_height, roi_width = img_roi.shape[0:2]

                    # Inset the per-image classification rectangle so the
                    # label text drawn above its top edge stays inside the
                    # frame (cv.getTextSize for our default font is ~14px,
                    # plus a 5px gap → 25 covers it with breathing room).
                    pad = 25
                    x0 = min(pad, max(0, roi_width  - 1))
                    y0 = min(pad, max(0, roi_height - 1))
                    x1 = max(0,  roi_width  - 1 - pad)
                    y1 = max(0,  roi_height - 1 - pad)

                    result = self.cls(img_roi, **self.detection)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": r[0], "conf": r[1], "center": [int(width/2), int(height/2)],
                    "corners": [_roi.pxl_to_orig([x0, y0]),
                                _roi.pxl_to_orig([x1, y0]),
                                _roi.pxl_to_orig([x1, y1]),
                                _roi.pxl_to_orig([x0, y1])]} for r in result]
                elif self.detection["cmd"] == "vlm":
                    # this frame's ROI crop is the one view judged; several
                    # views of one part come from the caller as run(data=[...])
                    view = {"img": img_roi.copy(), "offset": (_roi.x, _roi.y)}
                    retval = self._vlm_answer([view], kwargs.get("references"),
                                              kwargs.get("prompt"), camera_data["timestamp"])
                elif self.detection["cmd"] == "cam_fit" and camera_data["K"] is not None:
                    # the camera itself in world, found from the fixture plates' holes and edges and proved
                    # (camera_fit): the whole frame as the camera gave it (no intensity / colour / ROI - the
                    # holes are read as they are). camera_in_world (the scene's lens pose) is the start and
                    # the bound, so the result is already in world - never frame-applied. A FAIL finds
                    # nothing (like any detection); the drawn image shows every gate.
                    from dorna_vision import camera_fit
                    res, pic = camera_fit.fit(_img, camera_data["K"], camera_data["D"],
                                              {"holes": self.detection["holes"], "plates": self.detection["plates"],
                                               "lens_T": self.frame_mat_inv.tolist()},
                                              limits=self.detection.get("limits"))
                    img_adjust = cv.resize(pic, (width, height), interpolation=cv.INTER_LINEAR)
                    retval = [{"timestamp": camera_data["timestamp"], "cls": "cam_fit", "conf": 1,
                               "center": [width / 2, height / 2], "corners": [[0, 0], [width, 0], [width, height], [0, height]],
                               "tvec": res["tvec"], "rvec": res["rvec"], "gates": res["gates"], "fit": res["fit"],
                               "rivals": res["rivals"], "seconds": res["seconds"], "outlines": res["outlines"]}] if res["result"] == "PASS" else []
                elif self.detection["cmd"] == "foreign_object":
                    # What the frame has that the reference frame does not. The reference is the whole adjusted
                    # frame of a run with reference=True (nothing is found on that run); each check puts THIS run's
                    # ROI on both, so both are masked alike - the area to watch, and what to leave out, is the
                    # ROI the caller gives. "conf" (detection settings) is the alarm level; each box's conf is
                    # its strongest cell (FOREIGN_OBJECT). The reference goes through the ROI once per
                    # (reference, ROI), not every run.
                    if kwargs.get("reference"):
                        self._fo_reference = img_adjust.copy()
                        self._fo_reference_roi = None
                        retval = []
                    else:
                        if self._fo_reference is None or self._fo_reference.shape != img_adjust.shape:
                            raise ValueError("foreign_object: no reference frame of this size - run it once with "
                                             "reference=True on the bench as it should be")
                        key = json.dumps(roi_kwargs, sort_keys=True, default=lambda v: v.tolist())
                        if self._fo_reference_roi != key:
                            self.foreign_object.reference(ROI(self._fo_reference, **roi_kwargs).img)
                            self._fo_reference_roi = key
                        result = self.foreign_object(img_roi, **self.detection)
                        retval = [{"timestamp": camera_data["timestamp"], "cls": "foreign_object", "conf": r["conf"],
                                   "center": _roi.pxl_to_orig(r["center"]),
                                   "corners": [_roi.pxl_to_orig(x) for x in r["corners"]], "cells": r["cells"]}
                                  for r in result]
            # add id
            for i in range(len(retval)):
                retval[i]["id"] = i

            # sort
            if "cmd" in self.sort:
                if self.sort["cmd"] == "shuffle":
                    retval = Sort().shuffle(retval)
                elif self.sort["cmd"] == "conf":
                    retval = Sort().conf(retval, ascending=self.sort["ascending"])
                elif self.sort["cmd"] == "pxl":
                    retval = Sort().pixel(retval, pxl=self.sort["pxl"], ascending=self.sort["ascending"])
                elif self.sort["cmd"] == "area":
                    retval = Sort().area(retval, ascending=self.sort["ascending"])

            # ej
            if "ej" in self.camera_mount:
                for r in retval:
                    r["ej"] = list(self.camera_mount["ej"])

            # all
            self.retval["all"] = list(retval)
            
            # valid
            if self.sort["max_det"] <= 0:
                self.sort["max_det"] = len(retval)

            for r in retval:
                # max det
                if len(self.retval["valid"]) >= self.sort["max_det"]:
                    break

                # valid area, aspect ratio
                if "bb" in self.limit:
                    if not Valid().bb(r["corners"], **self.limit["bb"]):
                        continue

                # valid center
                if "center" in self.limit:
                    if not Valid().center(r["center"], **self.limit["center"]):
                        continue

                # draw bb
                if "cmd" in self.detection and self.detection["cmd"] not in ["aruco", "charuco", "cam_fit"] and "label" in self.display and self.display["label"]>=0:
                    color_label = self._color_for(r.get("cls"))
                    draw_corners(canvas(), r["cls"], r["conf"], r.get("polygon") or r["corners"], color=color_label, label=self.display["label"])
                    if "keypoints" in r:
                        draw_keypoints(canvas(), r["keypoints"], self.kp.skeleton_names(r["cls"]),
                                       [self.kp.keypoint_color(r["cls"], k["cls"]) for k in r["keypoints"]])

                # assign xyz if the data comes from camera
                if camera_data["depth_frame"] is not None and camera_data["K"] is not None:
                    r["xyz"] = self.xyz(r["center"])
                    for k in r.get("keypoints", ()):
                        k["xyz"] = self.xyz(k["center"])

                # xyz limit — an empty one is no limit, as bb and center
                # (the playground sends {} for a section that is off)
                if self.limit.get("xyz"):
                    if "xyz" not in r or not Valid().xyz(r["xyz"], **self.limit["xyz"]):
                        continue

                # 6D pose (plane / kp / PNP) and rvec/tvec limits used to
                # run here as a stage inside Detection.run(). They moved
                # to opt-in helper methods on this class:
                #   self.pose_plane(detection, plane)
                #   self.pose_kp(kp_list, kp_geometry)
                #   self.filter_rvec(results, **limits)
                #   self.filter_tvec(results, **limits)
                # Call them on the result list after run(). ArUco /
                # ChArUco still emit rvec/tvec from their cmd branches
                # because pose is intrinsic to those detectors.

                # append
                self.retval["valid"].append(dict(r))

            
            # save the annotated image / the ROI (display.save_img / save_img_roi),
            # written on a thread — the run never waits for the disk
            for key, prefix, img in (("save_img", "", img_adjust), ("save_img_roi", "roi_", img_roi)):
                value = (self.display or {}).get(key)
                if value:
                    path = self._save_path(value, prefix, camera_data["timestamp"])
                    thread = threading.Thread(target=_write_owned, args=(path, img))
                    thread.start()
                    self.thread_list.append(thread)


            # img
            self.img = img_adjust

            # retval — build a single dict and assign atomically so nothing
            # can observe `self.retval["camera_data"]` as None mid-update.
            cd_out = dict(camera_data) if isinstance(camera_data, dict) else {}
            cd_out["img"] = img_adjust
            cd_out["img_roi"] = img_roi
            self.retval["camera_data"] = cd_out
            self.retval["frame_mat_inv"] = self.frame_mat_inv.copy()

            # client save — THIS run's own copies (cd_out), stamped with this
            # run's timestamp, so a receiver can never get the next run's
            # picture under this one's name. The sink only queues; the
            # reply to this run is never delayed by the encode or the send.
            if self.push_fn is not None:
                for key, kind in (("client_save_img", "img"), ("client_save_img_roi", "img_roi")):
                    if self.display.get(key):
                        try:
                            self.push_fn(kind, cd_out[kind], camera_data["timestamp"],
                                         self.display[key])
                        except Exception:
                            # a push problem must never fail the detection
                            import traceback
                            traceback.print_exc()
        except Exception:
            # Print the full traceback to the server log, then RE-RAISE.
            # Swallowing here turned hard bugs (NameError, AttributeError,
            # TypeError, ...) into a silent empty result that the caller
            # couldn't distinguish from "nothing detected" — which is exactly
            # how the _color_for_class NameError stayed hidden. The server's
            # ws handler turns the raised exception into a client error
            # message, so failures surface in the UI instead of looking like
            # a clean zero-detection run.
            import traceback
            traceback.print_exc()
            raise

        return list(self.retval["valid"])


    # ── Draw-time color resolution ──────────────────────────────────
    # Color is a presentation concern (annotated overlay), not result
    # data — so it lives here, not in the result dicts. Looks up the
    # color the active ML model assigned to this class name; falls
    # back to green for classical detectors (no class palette) or
    # when the model wasn't loaded.
    def _color_for(self, cls_name):
        cmd   = (self.detection or {}).get("cmd")
        model = getattr(self, cmd, None) if cmd in ML_CMDS else None
        if model is None or cls_name not in getattr(model, "cls", ()):
            return (0, 255, 0)
        idx = list(model.cls).index(cls_name)
        return _color_for_class(idx, model.cls, model.colors)


    def grasp(self, target_id, target_rvec, gripper_opening,
              finger_wdith, finger_location,
              mask_type="bb", prune_factor=2,
              num_steps=360, search_angle=(0, 360)):
        from dorna_vision.grasp import collision_free_rvec
        return collision_free_rvec(
            target_id=target_id,
            target_rvec=target_rvec,
            gripper_opening=gripper_opening,
            finger_wdith=finger_wdith,
            finger_location=finger_location,
            detection_obj=self,
            mask_type=mask_type,
            prune_factor=prune_factor,
            num_steps=num_steps,
            search_angle=search_angle,
        )


    # ── 6D pose helpers ─────────────────────────────────────────────
    # Replace the old self.pose["cmd"] stage that ran inside Detection.run().
    # The user calls these AFTER detection on a result they care about,
    # which (a) keeps detection results free of conditionally-attached
    # rvec/tvec fields, (b) lets the user pick which method to apply
    # without baking it into the detection config, and (c) mirrors how
    # `grasp()` already works as an opt-in post-processing step.
    #
    # Both helpers read camera state from self.camera_data and the user
    # frame from self.frame_mat_inv — both are populated by the most
    # recent `run()`. Calling a pose helper before any run() yields no
    # camera context and the underlying pose function will raise.
    #
    # ArUco / ChArUco detections still carry rvec/tvec directly in their
    # result dicts (pose is intrinsic to those detectors); these helpers
    # are for the methods that aren't.

    def pose_plane(self, detection, plane, **kwargs):
        """
        Fit a plane to the depth points inside the detection's bounding
        box. Requires a depth frame from the most recent run().

        plane: list of at least 3 [x, y, z] points defining the plane
               geometry in the user's frame.

        Returns (rvec, tvec) in the user frame, or None if the fit
        failed (e.g. degenerate depth, fewer than 3 plane points).
        """
        cd = self.camera_data
        if (cd is None or cd.get("depth_frame") is None
                or not isinstance(plane, (list, tuple)) or len(plane) < 3):
            return None
        result = Plane().pose(
            detection["corners"], plane, self.camera,
            cd["depth_frame"], cd["depth_int"], self.frame_mat_inv,
            **kwargs,
        )
        if not result:
            return None
        return result[0], result[1]


    def pose_kp(self, kp_list, kp_geometry, **kwargs):
        """
        Compute 6D pose from a keypoint list. Picks the underlying
        method by geometry length:
          2 points  → Pose_two_point (depth-anchored 2-point pose)
          ≥4 points → PNP (perspective-n-point with RANSAC)
          (3 pts)   → not supported, returns None.

        kp_list:     one object's keypoints — a kp result's
                     `keypoints`, each {cls, conf, center, xyz?}.
        kp_geometry: dict mapping keypoint name → [x, y, z] in the
                     object's reference frame. Names not in kp_list
                     are ignored; extra kp_list entries with names
                     not in kp_geometry are also ignored.

        Returns (rvec, tvec) in the user frame, or None if pose failed.
        """
        cd = self.camera_data
        if cd is None or cd.get("K") is None or not kp_list or not kp_geometry:
            return None
        n = len(kp_geometry)
        if n == 2:
            result = Pose_two_point().pose(
                kp_list=kp_list, kp_geometry=kp_geometry,
                camera_matrix=cd["K"], dist_coeffs=cd["D"],
                frame_mat_inv=self.frame_mat_inv, **kwargs,
            )
        elif n >= 4:
            result = PNP().pose(
                kp_list=kp_list, kp_geometry=kp_geometry,
                camera_matrix=cd["K"], dist_coeffs=cd["D"],
                frame_mat_inv=self.frame_mat_inv, **kwargs,
            )
        else:
            return None
        if not result:
            return None
        return result[0], result[1]


    # ── Pose-based filters ──────────────────────────────────────────
    # Returns a NEW filtered list — never mutates the input. Entries
    # without rvec/tvec are dropped (they obviously can't pass an
    # rvec/tvec constraint). Pair these with the pose helpers above:
    # compute pose first, attach to results, then filter.

    def filter_rvec(self, detections, **limits):
        """
        Keep detections whose rvec satisfies the angle constraints.
        See Valid().rvec for accepted kwargs (rvec_base, x_angle,
        y_angle, z_angle, inv).
        """
        return [
            d for d in detections
            if "rvec" in d and Valid().rvec(d["rvec"], **limits)
        ]


    def filter_tvec(self, detections, **limits):
        """
        Keep detections whose tvec lies inside the x/y/z range. See
        Valid().tvec for accepted kwargs (x, y, z, inv).
        """
        return [
            d for d in detections
            if "tvec" in d and Valid().tvec(d["tvec"], **limits)
        ]


    def close(self):
        # Under the run lock: close() releases the models an in-flight
        # run() is still using (detection_remove can land mid-run), so it
        # waits for that run to finish instead of pulling the model out
        # from under it.
        with self._run_lock:
            # save image
            for thread in self.thread_list:
                thread.join()

            # ML models — each frees its engine's resources (TensorRT: GPU memory)
            for name in ML_CMDS + ("ocr",):
                if getattr(self, name, None) is not None:
                    getattr(self, name).__del__()