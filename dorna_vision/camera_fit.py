"""
Camera fit: where a fixed camera sits over the bench, found from the photo and proved. No AI.

Runs as the detection cmd "cam_fit" (detect.py): the detection's settings carry the scene's holes, plates and
optional gate limits, the run's camera_in_world is lens_T. This module only does geometry - it never knows what a
rack, an item or a project is.

  request = {
    "holes":  [[x, y, z], ...]        fixture-plate holes, world mm
    "plates": [[4 corners], ...]      each plate's top rectangle, world mm
    "lens_T": 4x4                     where the scene puts the lens (z = the view direction), world mm
  }

Only things that cannot be put in the wrong place are used: plate holes and plate edges. The scene's lens pose is
the start and the bound - the fit stays within 50 mm / 5 deg of it, so no other turn of the camera is searched.

  1. line the hole grid up with the photo's dark round dots: yaw +-4 deg, height +-30 mm, x/y within ONE hole cell
     (the grid repeats every 25 mm, so which cell is step 2's job) - one vectorized lookup; then a least-squares
     refine of all 6 numbers on the matched holes.
  2. which cell: the plates' edges rank the cells within +-2 holes. Lines along y judge x, lines along x judge y - a
     slide along a line cannot be judged by it.
  3. gates, all must pass: holes (count + spread), accuracy (median / 95 % px), hold-out (fit on half the holes,
     the other half agrees), scene (within 50 mm / 5 deg of the scene's lens pose), edges (plate edges on a photo
     edge well above chance), neighbours (beats each one-hole slide by >= 20 %).

:func:`fit` returns (result, picture): result["result"] is "PASS" or "FAIL"; on PASS result["tvec"] / result["rvec"]
are the camera (the lens frame) in world - mm / rotation vector in degrees, as a detection reports a pose, and
result["outlines"] the plates in the photo's pixels, their sides bent as the lens bends them.
"""
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from dorna2 import pose as dorna_pose

LIMITS = dict(min_holes=150, spread=0.5, median_px=1.0, p95_px=2.5, holdout_px=1.5, scene_mm=50.0, scene_deg=5.0,
              edge_x_chance=2.0, margin=0.20)
SCALE = 0.5            # edges are judged on the half-resolution image
EDGE_TOL = 2.0         # px (half resolution): "on a photo edge" = a Canny edge this close
HOLE_TOL = 4.0         # px (full resolution): a hole "matches" a dot this close
HOLE_PITCH = 25.0      # mm between plate holes


# ---- the fit --------------------------------------------------------------------------------------------------------

def fit(img, K, D, request, limits=None):
    """Fit and prove the camera pose. ``img`` BGR (full resolution, the frame K/D belong to), ``K`` 3x3, ``D`` the
    OpenCV distortion (4..14 values). Returns (result dict, check picture BGR at half resolution)."""
    t_start = time.time(); laps = []
    lap = lambda n: laps.append((n, time.time()))
    LIM = dict(LIMITS, **(limits or {}))
    K = np.asarray(K, float); D = np.asarray(D, float).ravel()
    H, W = img.shape[:2]
    HOLES = np.asarray(request["holes"], float)
    LT = np.asarray(request["lens_T"], float); cam0 = LT[:3, 3]
    R0 = LT[:3, :3].T                                   # world -> camera rows (camera = lens frame, z = view)
    gates = []

    def gate(name, ok, value, limit, note=""):
        gates.append({"gate": name, "pass": bool(ok), "value": value, "limit": limit, "note": note})

    # photo: dots (holes) and edges
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (0, 0), 1.5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 22)
    _, _, st, cen = cv2.connectedComponentsWithStats(th, connectivity=8)
    ok = (st[:, 4] >= 25) & (st[:, 4] <= 400) & (st[:, 2] <= 30) & (st[:, 3] <= 30) & (np.abs(st[:, 2] - st[:, 3]) <= 7) \
         & (st[:, 4] > 0.55 * st[:, 2] * st[:, 3]); ok[0] = False
    dots = cen[ok]
    if len(dots) < 10:
        gate("holes", False, f"{len(dots)} round dark dots in the photo", ">= 10 to start")
        return _result(gates, laps, t_start, None), _picture(img, gates)
    tree = cKDTree(dots)
    S = SCALE; W2, H2 = int(W * S), int(H * S)
    gs = cv2.GaussianBlur(cv2.resize(g, (W2, H2), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    med = float(np.median(gs)); PE = cv2.Canny(gs, int(max(10, 0.66 * med)), int(min(255, 1.33 * med))) > 0
    ON = cv2.distanceTransform((~PE).astype(np.uint8), cv2.DIST_L2, 3) <= EDGE_TOL
    CHANCE = float(ON.mean())
    lap("photo")

    def proj(p, X=HOLES):
        return cv2.projectPoints(X, p[:3], p[3:6], K, D)[0].reshape(-1, 2)

    def front(p, X=HOLES):
        R = cv2.Rodrigues(p[:3])[0]; Xc = X @ R.T + p[3:6]
        return (Xc[:, 2] > 50) & (np.hypot(Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]) < 1.4)

    def inside(uv, W_=W, H_=H):
        return (uv[:, 0] > 0) & (uv[:, 0] < W_ - 1) & (uv[:, 1] > 0) & (uv[:, 1] < H_ - 1)

    def matches(p, tol):
        uv = proj(p); m = front(p) & inside(uv); idx = np.where(m)[0]
        d, j = tree.query(uv[idx]); k = d < tol
        return idx[k], j[k], d[k]

    def refine(p, tols=(12, 8, 5, 4)):
        for tol in tols:
            hi, di, _ = matches(p, tol)
            if len(hi) < 6:
                break
            p = least_squares(lambda q: (proj(q, HOLES[hi]) - dots[di]).ravel(), p, loss="soft_l1", f_scale=2.0,
                              x_scale="jac").x
        return p

    # 1. line the hole grid up around the scene's lens pose. Looking (about) straight down, the holes (one height) are a turned,
    # scaled copy: in lens-undistorted coordinates an x/y step is a plain shift - a lookup per hole in a dot map.
    und = cv2.undistortPointsIter(dots.reshape(-1, 1, 2), K, D, None, None,
                                  (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9)).reshape(-1, 2)
    CELL = 4.0 / K[0, 0]; LN = 1.4; NM = int(2 * LN / CELL) + 1
    dmap = np.zeros((NM, NM), np.uint8)
    u = und[np.hypot(und[:, 0], und[:, 1]) < LN]; ij = ((u + LN) / CELL).astype(int)
    dmap[ij[:, 1], ij[:, 0]] = 1
    dmap = cv2.dilate(dmap, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))            # ~ +-8 px
    dmap[0, :] = dmap[-1, :] = dmap[:, 0] = dmap[:, -1] = 0; DFLAT = dmap.ravel()
    z0 = float(np.median(HOLES[:, 2])); hxy = HOLES[:, :2] - cam0[:2]
    SH = np.arange(-HOLE_PITCH / 2, HOLE_PITCH / 2, HOLE_PITCH / 10)
    SX, SY = np.meshgrid(SH, SH); SHIFTS = np.c_[SX.ravel(), SY.ravel()]

    def align():
        best = (-1, None)
        for dyaw in np.radians(np.arange(-4, 4.1, 1)):
            c, s = np.cos(dyaw), np.sin(dyaw)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R0          # turned about the lens's own axis
            A = R[:2, :2] / np.linalg.norm(R[:2, :2], axis=1, keepdims=True)
            for dz in range(-30, 31, 10):
                h = cam0[2] + dz - z0
                xn = (hxy @ A.T / h)[None, :, :] - (SHIFTS @ A.T / h)[:, None, :]
                ix = ((xn + LN) * (1.0 / CELL)).astype(np.int32); np.clip(ix, 0, NM - 1, out=ix)
                cnt = DFLAT[ix[..., 1] * NM + ix[..., 0]].sum(1, dtype=np.int32)
                k = int(cnt.argmax())
                if cnt[k] > best[0]:
                    Rh = np.zeros((3, 3)); Rh[:2, :2] = A
                    Rh[2, 2] = np.sign(np.linalg.det(A))                       # a proper rotation: det(Rh) = +1
                    C = np.r_[cam0[:2] + SHIFTS[k], cam0[2] + dz]
                    best = (int(cnt[k]), np.r_[cv2.Rodrigues(Rh)[0].ravel(), -Rh @ C])
        return best

    p0 = refine(align()[1])
    lap("holes")

    # 2. which cell: plate edges, split by direction
    pts = {"x": [], "y": []}
    for c4 in request["plates"]:
        c4 = np.asarray(c4, float)
        for a, b in zip(c4, np.roll(c4, -1, 0)):
            n = max(int(np.linalg.norm(b - a)), 2)
            seg = a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None]
            pts["x" if abs(b[1] - a[1]) > abs(b[0] - a[0]) else "y"].append(seg)
    PX = np.vstack(pts["x"]) if pts["x"] else np.zeros((0, 3)); PY = np.vstack(pts["y"]) if pts["y"] else np.zeros((0, 3))

    def share(p, X, keep=False):
        if not len(X):
            return (None, None, None) if keep else None
        uv = proj(p, X) * S; m = front(p, X) & inside(uv, W2, H2)
        if not m.any():
            return (0.0, None, None) if keep else 0.0
        uu = np.round(uv[m]).astype(int); on = ON[uu[:, 1], uu[:, 0]]
        v = round(float(on.mean()), 3)
        return (v, uu, on) if keep else v

    def plates(p):
        sx, sy = share(p, PX), share(p, PY)
        vals = [v for v in (sx, sy) if v is not None]
        return {"x": sx, "y": sy, "all": round(float(np.mean(vals)), 3) if vals else 0.0}

    cands = {}

    def cand(i, j, refined=False):
        key = (i, j)
        if key not in cands:
            R = cv2.Rodrigues(p0[:3])[0]
            pn = p0.copy(); pn[3:6] = p0[3:6] - R @ np.array([HOLE_PITCH * i, HOLE_PITCH * j, 0.0])   # camera moved
            cands[key] = {"p": pn, "plates": plates(pn)}
        c = cands[key]
        if refined and "holes" not in c:
            if key != (0, 0):
                c["p"] = refine(c["p"], (5, 4)); c["plates"] = plates(c["p"])
            c["holes"] = len(matches(c["p"], HOLE_TOL)[0])
        return c

    for i in range(-2, 3):
        for j in range(-2, 3):
            cand(i, j)
    top = sorted(cands, key=lambda k: -cands[k]["plates"]["all"])[:3]
    for k in top:
        cand(*k, refined=True)
    bi, bj = max(top, key=lambda k: cands[k]["plates"]["all"])
    fc = cands[(bi, bj)]; p = fc["p"]
    lap("cells")
    hi, di, d = matches(p, HOLE_TOL)
    R = cv2.Rodrigues(p[:3])[0]; C = -R.T @ p[3:6]

    # 3. gates
    uvm = dots[di]
    spread = min(float(np.ptp(uvm[:, 0]) / W), float(np.ptp(uvm[:, 1]) / H)) if len(di) else 0.0
    gate("holes", len(hi) >= LIM["min_holes"] and spread >= LIM["spread"], f"{len(hi)} matched, spread {spread:.0%}",
         f">= {LIM['min_holes']}, spread >= {LIM['spread']:.0%}", "matched holes and how much of the image they cover")
    med_e = float(np.median(d)) if len(d) else 99.0; p95 = float(np.percentile(d, 95)) if len(d) else 99.0
    gate("accuracy", med_e <= LIM["median_px"] and p95 <= LIM["p95_px"], f"median {med_e:.2f} px, 95% {p95:.2f} px",
         f"<= {LIM['median_px']} / {LIM['p95_px']} px")
    if len(hi) >= 12:
        o = np.argsort(hi); A_, B_ = o[0::2], o[1::2]                         # every other hole by scene index
        pa = least_squares(lambda x: (proj(x, HOLES[hi[A_]]) - dots[di[A_]]).ravel(), p, loss="soft_l1", f_scale=2.0,
                           x_scale="jac").x
        ho = float(np.median(np.linalg.norm(proj(pa, HOLES[hi[B_]]) - dots[di[B_]], axis=1)))
    else:
        ho = 99.0
    gate("hold-out", ho <= LIM["holdout_px"], f"{ho:.2f} px", f"<= {LIM['holdout_px']} px",
         "fit on half the holes, median error on the other half")
    dist = float(np.linalg.norm(C - cam0))
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
    gate("scene", dist <= LIM["scene_mm"] and ang <= LIM["scene_deg"], f"{dist:.1f} mm, {ang:.1f} deg",
         f"<= {LIM['scene_mm']} mm, {LIM['scene_deg']} deg", "fitted camera vs the scene's lens pose")
    score = fc["plates"]["all"]
    gate("edges", score >= LIM["edge_x_chance"] * CHANCE, f"{score:.0%} (chance {CHANCE:.0%})",
         f">= {LIM['edge_x_chance']}x chance", "plate edges on a photo edge")
    riv = []
    for nm, a, b, ax in (("+x one hole", 1, 0, "x"), ("-x one hole", -1, 0, "x"),
                         ("+y one hole", 0, 1, "y"), ("-y one hole", 0, -1, "y")):
        c = cand(bi + a, bj + b, refined=True); mine, theirs = fc["plates"][ax] or 0.0, c["plates"][ax] or 0.0
        riv.append({"rival": nm, "judged_by": ax, "holes": c["holes"], "fit_score": mine, "rival_score": theirs,
                    "fit_better_by": round(mine / max(theirs, 1e-6) - 1, 3)})
    worst = min(riv, key=lambda r: r["fit_better_by"])
    gate("neighbours", worst["fit_better_by"] >= LIM["margin"],
         f"closest rival '{worst['rival']}': fit better by {worst['fit_better_by']:+.0%}", f">= +{LIM['margin']:.0%}",
         "each one-hole slide, judged by the plate lines across it")
    lap("gates")

    # picture: holes (cyan matched / magenta not), plate edges (green on an edge / red off)
    vis = (cv2.resize(img, (W2, H2), interpolation=cv2.INTER_AREA) * 0.55).astype(np.uint8)
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    o = np.zeros_like(vis)
    for X in (PX, PY):
        _, uu, on = share(p, X, keep=True)
        if uu is not None:
            o[uu[~on, 1], uu[~on, 0]] = (0, 0, 255); o[uu[on, 1], uu[on, 0]] = (0, 230, 0)
    o = cv2.dilate(o, np.ones((2, 2), np.uint8)); mm = o.any(2); vis[mm] = o[mm]
    uv = proj(p); mh = front(p) & inside(uv); dd, _ = tree.query(uv)
    for (x, y), e in zip(uv[mh] * S, dd[mh]):
        cv2.circle(vis, (int(x), int(y)), 5, (255, 255, 0) if e < HOLE_TOL else (255, 0, 255), 2)
    T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = C                          # camera -> world
    xyzabc = dorna_pose.T_to_xyzabc(T)
    along = np.linspace(0, 1, 16, endpoint=False)[:, None]
    outlines = [proj(p, np.vstack([a + (b - a) * along for a, b in zip(o, np.roll(o, -1, axis=0))])).tolist()
                for o in (np.asarray(q, float) for q in request["plates"])]
    extra = {"outlines": outlines, "tvec": [float(v) for v in xyzabc[:3]], "rvec": [float(v) for v in xyzabc[3:]], "cell": [bi, bj],
             "chance": round(CHANCE, 3), "size": [W, H], "fit": {"holes": len(hi), "plates": fc["plates"]},
             "rivals": riv, "limits": LIM}
    return _result(gates, laps, t_start, extra), _picture(vis, gates, drawn=True)


def _result(gates, laps, t_start, extra):
    ok = bool(gates) and all(g["pass"] for g in gates)
    t = {n: round(tt - (laps[i - 1][1] if i else t_start), 2) for i, (n, tt) in enumerate(laps)}
    r = {"result": "PASS" if ok else "FAIL", "gates": gates, "seconds": round(time.time() - t_start, 2), "timing": t}
    r.update(extra or {})
    if not ok:
        r.pop("tvec", None); r.pop("rvec", None)           # a failed fit hands out no pose
    return r


def _picture(img, gates, drawn=False):
    vis = img if drawn else (cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)) * 0.55).astype(np.uint8)
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    ok = bool(gates) and all(g["pass"] for g in gates)
    cv2.rectangle(vis, (0, 0), (760, 60 + 42 * len(gates)), (0, 0, 0), -1)
    cv2.putText(vis, "PASS" if ok else "FAIL", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 230, 0) if ok else (0, 0, 255), 4)
    for i, g in enumerate(gates):
        cv2.putText(vis, f"{'ok' if g['pass'] else 'FAIL'}  {g['gate']}: {g['value']}", (20, 95 + 42 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 0) if g["pass"] else (0, 0, 255), 2)
    return vis
