import cv2 as cv
import numpy as np

from dorna_vision import ownership
cv.setRNGSeed(0)

"""
pre define dictionary 
    DICT_4X4_50,
    DICT_4X4_100,
    DICT_4X4_250,
    DICT_4X4_1000,
    DICT_5X5_50,
    DICT_5X5_100,
    DICT_5X5_250,
    DICT_5X5_1000,
    DICT_6X6_50,
    DICT_6X6_100,
    DICT_6X6_250,
    DICT_6X6_1000,
    DICT_7X7_50,
    DICT_7X7_100,
    DICT_7X7_250,
    DICT_7X7_1000,
    DICT_ARUCO_ORIGINAL,
    DICT_APRILTAG_16h5,
    DICT_APRILTAG_25h9,
    DICT_APRILTAG_36h10,
    DICT_APRILTAG_36h11
refine method
    CORNER_REFINE_NONE,
    CORNER_REFINE_SUBPIX,
    CORNER_REFINE_CONTOUR,
    CORNER_REFINE_APRILTAG
"""
# Only what every OpenCV build has: the Jetson's (NVIDIA's 4.8, no contrib)
# lacks cv.aruco's old functions: detectMarkers, interpolateCornersCharuco,
# estimatePose*. The code below makes the calls they wrap.

def _marker_pose(obj, corners, camera_matrix, dist_coeffs):
    """One marker's pose from its 4 corners: rvec, tvec, each (3,) float32."""
    _, rvec, tvec = cv.solvePnP(obj, corners.reshape(4, 1, 2), camera_matrix, dist_coeffs)
    return rvec.reshape(3).astype(np.float32), tvec.reshape(3).astype(np.float32)


class Aruco(object):
    """High-accuracy ArUco detector with pose estimation."""
    def __init__(self,
                 dictionary="DICT_5X5_1000",   # more robust than 4x4
                 refine="CORNER_REFINE_APRILTAG",
                 subpix=False,
                 marker_length=20,            # physical marker length (mm or your unit)
                 marker_size=200,             # pixels when generating marker
                 win_size=(5, 5),
                 scale=1,                       # upscale factor for detection
                 **kwargs):                    
        super(Aruco, self).__init__()
        self.dictionary   = cv.aruco.getPredefinedDictionary(getattr(cv.aruco, dictionary))
        self.refine       = refine
        self.subpix       = subpix
        self.marker_length= marker_length
        self.marker_size  = marker_size
        self.win_size     = win_size
        self.scale        = scale

        self.prms = cv.aruco.DetectorParameters()
        # Adaptive thresholding: wider, finer steps
        self.prms.adaptiveThreshWinSizeMin  = 7
        self.prms.adaptiveThreshWinSizeMax  = 7
        self.prms.adaptiveThreshWinSizeStep = 1
        self.prms.adaptiveThreshConstant    = 7
        # Contour filtering
        self.prms.minMarkerPerimeterRate      = 0.02
        self.prms.maxMarkerPerimeterRate      = 4.0
        self.prms.polygonalApproxAccuracyRate = 0.02
        # Corner refinement (APRILTAG style)
        # SUBPIX is done in _refine_subpix: OpenCV 4.8 (the Jetson's) refines a
        # small marker with the full window, onto its neighbours' corners
        self.prms.cornerRefinementMethod        = getattr(
            cv.aruco, "CORNER_REFINE_NONE" if self.refine == "CORNER_REFINE_SUBPIX" else self.refine)
        self.prms.cornerRefinementWinSize       = 31
        self.prms.cornerRefinementMaxIterations = 100
        self.prms.cornerRefinementMinAccuracy   = 1e-7

    def create(self, board_path="board.png", marker_id=0):
        board = cv.aruco.generateImageMarker(self.dictionary, marker_id, self.marker_size)
        cv.imwrite(board_path, board)
        ownership.own(board_path)

    def _refine_subpix(self, gray, corners):
        """CORNER_REFINE_SUBPIX as OpenCV 4.10 does it: each marker's window is
        0.3 of one of its cells, at most cornerRefinementWinSize. In place."""
        cells = self.dictionary.markerSize + 2 * self.prms.markerBorderBits
        for c in corners:
            pts = c.reshape(4, 2)
            cell = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).mean() / cells
            win = min(max(1, round(0.3 * float(cell))), self.prms.cornerRefinementWinSize)
            cv.cornerSubPix(
                gray, c, winSize=(win, win), zeroZone=(-1, -1),
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER,
                          self.prms.cornerRefinementMaxIterations, self.prms.cornerRefinementMinAccuracy)
            )

    def corner(self, img):
        """
        Detect ArUco corners with upsampling + CLAHE (+ optional subpix),
        then scale corners back to the original resolution.
        """
        gray_orig = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        gray = cv.resize(gray_orig, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_CUBIC)
        #gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
        gray = cv.GaussianBlur(gray, (3, 3), 0)

        corners_up, ids, rejected_up = cv.aruco.ArucoDetector(self.dictionary, self.prms).detectMarkers(gray)
        if self.refine == "CORNER_REFINE_SUBPIX":
            self._refine_subpix(gray, corners_up)

        if self.subpix and corners_up:
            for c in corners_up:
                cv.cornerSubPix(
                    gray, c, winSize=self.win_size, zeroZone=(-1,-1),
                    criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
                )

        corners  = [c.astype(np.float32) / self.scale for c in corners_up]
        rejected = [r.astype(np.float32) / self.scale for r in rejected_up]

        return corners, ids, rejected, gray_orig

    def pose(self, img, camera_matrix, dist_coeffs):
        """
        Each marker's pose (solvePnP); its origin is the marker's top-left corner.
        Returns rvecs, tvecs with shape (N,3), corners, ids, gray.
        """
        corners, ids, rejected, gray = self.corner(img)

        if ids is None or len(corners) == 0:
            return np.empty((0,3), np.float32), np.empty((0,3), np.float32), corners, ids, gray

        # Pose estimation
        m = float(self.marker_length)
        obj = np.array([[0, 0, 0], [m, 0, 0], [m, m, 0], [0, m, 0]], dtype=np.float32)
        poses = [_marker_pose(obj, c, camera_matrix, dist_coeffs) for c in corners]
        rvecs = np.array([p[0] for p in poses])
        tvecs = np.array([p[1] for p in poses])

        # Enforce cheirality (Z>0), retry with reversed winding if needed
        obj_cw  = np.array([[-m/2,  m/2, 0.0],
                            [ m/2,  m/2, 0.0],
                            [ m/2, -m/2, 0.0],
                            [-m/2, -m/2, 0.0]], dtype=np.float32)
        obj_ccw = obj_cw[[0,3,2,1], :]

        for i in range(len(corners)):
            if tvecs[i,2] > 0:
                continue
            img_pts = corners[i].reshape(4,2).astype(np.float32)
            r_alt, t_alt = _marker_pose(obj_cw, img_pts[[0,3,2,1], :], camera_matrix, dist_coeffs)

            def reproj_err(rvec, tvec, obj):
                proj, _ = cv.projectPoints(obj, rvec.reshape(3,1), tvec.reshape(3,1), camera_matrix, dist_coeffs)
                return float(np.mean(np.linalg.norm(proj.reshape(-1,2) - img_pts, axis=1)))

            if t_alt[2] > 0:
                err_cur = reproj_err(rvecs[i], tvecs[i], obj_cw)
                err_alt = reproj_err(r_alt,     t_alt,     obj_ccw)
                if err_alt < err_cur - 1e-6:
                    rvecs[i], tvecs[i] = r_alt, t_alt

        return rvecs, tvecs, corners, ids, gray


class Charuco(object):
    def __init__(
        self,
        sqr_x=7, sqr_y=7,
        sqr_length=30, marker_length=24,
        dictionary="DICT_5X5_1000",
        refine="CORNER_REFINE_SUBPIX",
        subpix=True,
        win_size=(5, 5),
        scale=1,                # upsample factor for sub‑pixel
        # --- new knobs ---
        pnp="SQPNP",           # "SQPNP" | "ITERATIVE" | "AP3P"
        use_ransac=True,
        ransac_reproj=2.0,     # px
        ransac_iters=200,
        ransac_conf=0.999,
        refine_lm=True,
        min_corners=4,
        use_norm_points=True,    # undistort to normalized coords before PnP
        **kwargs,
    ):
        # subpix flag for chess intersections
        self.subpix = subpix
        self.scale  = scale
        self.win_size = win_size

        # PnP options
        self.pnp = pnp
        self.use_ransac = use_ransac
        self.ransac_reproj = float(ransac_reproj)
        self.ransac_iters  = int(ransac_iters)
        self.ransac_conf   = float(ransac_conf)
        self.refine_lm = refine_lm
        self.min_corners = int(min_corners)
        self.use_norm_points = bool(use_norm_points)

        # build a matching ArUco detector (with sub‑pixel or not)
        self.aruco = Aruco(
            dictionary=dictionary,
            refine=refine,
            subpix=False,     # we do sub‑pix ourselves on Charuco corners
            marker_length=marker_length,
            win_size=self.win_size,
            scale=self.scale
        )
        # create a Charuco board
        self.board = cv.aruco.CharucoBoard(
            (sqr_x, sqr_y),
            sqr_length,
            marker_length,
            self.aruco.dictionary
        )
        # use the contrib factory for the best defaults
        self.prms = cv.aruco.DetectorParameters()
        self.prms.adaptiveThreshConstant = 7

    # --- helpers (added) ---
    def _pnp_flag(self):
        name = (self.pnp or "").upper()
        if name == "SQPNP":
            return cv.SOLVEPNP_SQPNP
        if name == "AP3P":
            return cv.SOLVEPNP_AP3P
        # default
        return cv.SOLVEPNP_ITERATIVE

    def _solve_with_pipeline(self, objPts_all, imgPts_all, K, D, rvec0, tvec0):
        """
        Runs: (optional) RANSAC -> solvePnP (chosen flag) -> LM refine.
        Returns rvec, tvec, inlier_indices (or None).
        """
        flag = self._pnp_flag()
        rvec, tvec = rvec0, tvec0
        inliers = None

        # RANSAC (on all points)
        if self.use_ransac and len(imgPts_all) >= self.min_corners:
            ok, rvec_r, tvec_r, inliers = cv.solvePnPRansac(
                objectPoints=objPts_all,
                imagePoints=imgPts_all,
                cameraMatrix=K,
                distCoeffs=D,
                useExtrinsicGuess=True,
                iterationsCount=self.ransac_iters,
                reprojectionError=self.ransac_reproj,
                confidence=self.ransac_conf,
                flags=flag
            )
            if ok and inliers is not None and len(inliers) >= self.min_corners:
                rvec, tvec = rvec_r, tvec_r
                idx = inliers.reshape(-1)
                objPts = objPts_all[idx]
                imgPts = imgPts_all[idx]
            else:
                objPts, imgPts = objPts_all, imgPts_all
                inliers = None
        else:
            objPts, imgPts = objPts_all, imgPts_all

        # main solve with chosen flag
        ok2, rvec_s, tvec_s = cv.solvePnP(
            objPts, imgPts, K, D,
            rvec, tvec, useExtrinsicGuess=True, flags=flag
        )
        if ok2:
            rvec, tvec = rvec_s, tvec_s

        # optional LM refine
        if self.refine_lm:
            try:
                cv.solvePnPRefineLM(objPts, imgPts, K, D, rvec, tvec)
            except Exception:
                pass

        return rvec, tvec, (inliers.reshape(-1) if inliers is not None else None)

    """
    save charuco board, and save the result in a file
    """
    def create(self, board_path="board.png", width=1000, height=1000, margin=0):
        cv.imwrite(board_path, self.board.generateImage((width,height), margin, margin))
        ownership.own(board_path)

    """
    detect charuco chess board corners
    """
    def corner(self, img, camera_matrix, dist_coeffs):
        """
        1) Call your robust ArUco.corner() to get:
            - marker corners already refined at upsampled scale
            - the ORIGINAL gray (gray0)
        2) Reconstruct the UPSAMPLED gray (exactly as Aruco.corner does)
        3) Scale those same marker corners up to that gray
        4) Interpolate Charuco intersections on that gray
        5) SubPix-refine the intersections (still on upsampled gray)
        6) Down-scale the Charuco intersections and return them
        """
        # 1) get marker corners + gray0 from your Aruco pipeline
        marker_corners, marker_ids, marker_rejected, gray0 = self.aruco.corner(img)
        if not marker_corners or marker_ids is None:
            return 0, [], [], gray0

        # 2) rebuild the exact upsampled gray
        gray_up = cv.resize(
            gray0, None,
            fx=self.scale, fy=self.scale,
            interpolation=cv.INTER_CUBIC
        )
        #gray_up = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray_up)
        gray_up = cv.GaussianBlur(gray_up, (5,5), 0)

        # 3) scale your marker corners *back up* to match gray_up coords
        mk_up = [ (c * self.scale).astype(np.float32) for c in marker_corners ]

        # 4) interpolate chessboard intersections
        charuco_up, charuco_ids, _, _ = cv.aruco.CharucoDetector(self.board).detectBoard(
            gray_up, markerCorners=mk_up, markerIds=marker_ids
        )
        resp = 0 if charuco_ids is None else len(charuco_ids)

        # 5) optional sub-pixel refine on the UPSAMPLED intersections
        if resp > 0 and self.subpix:
            cv.cornerSubPix(
                gray_up,
                charuco_up,
                winSize=self.win_size,
                zeroZone=(-1,-1),
                criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_MAX_ITER, 50, 1e-6)
            )

        # 6) scale the Charuco intersections back to original res
        if resp > 0:
            charuco_up /= self.scale

        # return: count, corners @ original resolution, ids, original gray
        return resp, charuco_up, charuco_ids, gray0

    def pose(self, img, camera_matrix, dist_coeffs, disp=True):
        # 1) Detect Charuco corners
        resp, charuco_corners, charuco_ids, gray_orig = self.corner(
            img, camera_matrix, dist_coeffs
        )
        if resp is None or resp <= 0 or charuco_ids is None or len(charuco_ids) < self.min_corners:
            return None, None, charuco_corners, charuco_ids, gray_orig, None

        # 2) Initial estimate (seed)
        obj_seed, img_seed = self.board.matchImagePoints(charuco_corners, charuco_ids)
        retval, rvec, tvec = cv.solvePnP(obj_seed, img_seed, camera_matrix, dist_coeffs)
        if not retval:
            return None, None, charuco_corners, charuco_ids, gray_orig, None

        # 3) Build the matching 3D points for each detected corner
        size_x, size_y = self.board.getChessboardSize()   # e.g. (7,7) squares
        sq = self.board.getSquareLength()
        obj_all = np.array(
            [[i*sq, j*sq, 0]
             for j in range(1, size_y)    # j=0 top row
             for i in range(1, size_x)],  # i=0 left column
            dtype=np.float32
        )
        ids = charuco_ids.flatten()
        objPts_all = obj_all[ids].astype(np.float32)                # (N,3)

        # 4) Prepare 2D points; optionally undistort to normalized coords
        #    Keep a copy of original pixels for final error computation.
        imgPts_px = charuco_corners.reshape(-1,2).astype(np.float32)

        if self.use_norm_points:
            # normalized coordinates (no distortion)
            undist = cv.undistortPoints(
                charuco_corners.astype(np.float32), camera_matrix, dist_coeffs
            )  # (N,1,2)
            imgPts_all = undist.reshape(-1,2).astype(np.float32)
            Kn = np.eye(3, dtype=np.float32)
            Dn = None
        else:
            imgPts_all = imgPts_px
            Kn, Dn = camera_matrix, dist_coeffs

        # 5) Robust PnP pipeline on chosen coordinate space
        rvec, tvec, _ = self._solve_with_pipeline(
            objPts_all, imgPts_all, Kn, Dn, rvec, tvec
        )

        # 6) Mean reprojection error (pixels in the ORIGINAL image space)
        proj, _ = cv.projectPoints(objPts_all, rvec, tvec, camera_matrix, dist_coeffs)
        proj_pts2d = proj.reshape(-1,2)
        errs = np.linalg.norm(imgPts_px - proj_pts2d, axis=1)
        mean_err = float(errs.mean()) if len(errs) else None

        # 7) Draw if requested
        if disp:
            cv.aruco.drawDetectedCornersCharuco(img, charuco_corners, charuco_ids)
            axis_len = sq * (size_x)
            cv.drawFrameAxes(img, camera_matrix, dist_coeffs, rvec, tvec, axis_len)

        # 8) Return everything plus error (same signature/order as yours)
        return rvec, tvec, charuco_corners, charuco_ids, gray_orig, mean_err


def main_charuco_corenr():
    test = Charuco(8, 8, 12, 8)

    img = cv.imread("board.png")
    response, charuco_corner, charuco_id, _ = test.corner(img)
    print(response, "\n", charuco_corner,"\n", charuco_id )
    cv.imshow("charuco", img)
    cv.waitKey(0)


def main_chess_corenr():
    test = Charuco(8, 8, 12, 8)

    img = cv.imread("board.png")
    response, corners = test.chess_corner(img)
    cv.imshow("charuco", img)
    cv.waitKey(0)


def main_charuco_create():
    test = Charuco(8, 8, 12, 8)
    test.create("board.png")
    

def main_aruco_create():
    arc = Aruco()
    arc.create()


if __name__ == '__main__':
    main_charuco_create()
    #main_aruco_create()
    #main_chess_corenr()
    main_charuco_corenr()