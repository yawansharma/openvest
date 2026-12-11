"""Stereo depth from the saved calibration, computed on the camera's low-res stream."""
import os, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor

CALIB = os.path.join(os.path.dirname(__file__), "..", "calibration", "stereo_calib.npz")


class StereoDepth:
    def __init__(self, size=(656, 492), max_disp=80, rows=(0.12, 0.85), calib=CALIB):
        d = np.load(calib)
        W, H = (int(x) for x in d["size"])           # calibration size (1640x1232)
        self.size = tuple(size)
        S = np.diag([size[0] / W, size[1] / H, 1.0])
        K1, K2 = S @ d["K1"], S @ d["K2"]
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, d["D1"], K2, d["D2"], self.size, d["R"], d["T"],
                                                     flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.m1 = cv2.initUndistortRectifyMap(K1, d["D1"], R1, P1, self.size, cv2.CV_16SC2)
        self.m2 = cv2.initUndistortRectifyMap(K2, d["D2"], R2, P2, self.size, cv2.CV_16SC2)
        self.f = float(P1[0, 0]); self.cx = float(P1[0, 2]); self.cy = float(P1[1, 2])
        self.B = float(np.linalg.norm(d["T"])) / 1000.0           # metres
        self.y0, self.y1 = int(rows[0] * size[1]), int(rows[1] * size[1])   # band that is matched
        self.max_disp = max_disp
        self.min_depth = self.f * self.B / (max_disp - 1)
        mk = lambda: cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=max_disp, blockSize=5, P1=8 * 25, P2=32 * 25,
            uniquenessRatio=12, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM)
        # Two horizontal strips matched in parallel (measured 99 ms -> 65 ms; 3-4 strips were slower on the Pi 5).
        self.sgbm = [mk(), mk()]; self.pool = ThreadPoolExecutor(2); self.overlap = 12

    def rectify(self, left_bgr, right_bgr):
        return cv2.remap(left_bgr, *self.m1, cv2.INTER_LINEAR), cv2.remap(right_bgr, *self.m2, cv2.INTER_LINEAR)

    def compute(self, left_bgr, right_bgr):
        """Frames must already be self.size. Returns (depth_m HxW float32 with NaN where unknown, rectified left)."""
        l, r = self.rectify(left_bgr, right_bgr)
        gl = cv2.cvtColor(l[self.y0:self.y1], cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r[self.y0:self.y1], cv2.COLOR_BGR2GRAY)
        H, ov = gl.shape[0], self.overlap; mid = H // 2
        top = self.pool.submit(self.sgbm[0].compute, gl[:mid + ov], gr[:mid + ov])
        bot = self.sgbm[1].compute(gl[mid - ov:], gr[mid - ov:])
        disp = np.vstack([top.result()[:mid], bot[ov:]]).astype(np.float32) / 16.0
        depth = np.full(self.size[::-1], np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth[self.y0:self.y1] = np.where(disp > 1.0, self.f * self.B / disp, np.nan)
        return depth, l
