"""Stereo depth from the saved calibration, computed on the camera's low-res stream."""
import os, math, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor

CALIB = os.path.join(os.path.dirname(__file__), "..", "calibration", "stereo_calib.npz")


class TemporalFilter:
    """Edge-aware recursive filter on DISPARITY (stereo noise is ~constant in disparity, not in metres).
    - values that agree with the history are averaged (jitter ~/2)
    - a moderate change (< ~2.5 px, e.g. walking toward something) replaces the history at once; a BIG jump must be seen in 2 consecutive
      frames first (one-frame mismatches, the main flicker, are ignored)
    - a pixel that drops out for a frame or two keeps its last value (no flicker holes); never more than `hold` frames."""
    def __init__(self, alpha=0.4, hold=2, tol_px=0.75, tol_rel=0.05, conf_px=2.0, conf_rel=0.15, quick_px=1.5, quick_rel=0.12):
        self.alpha, self.hold, self.tol_px, self.tol_rel, self.conf_px, self.conf_rel = alpha, hold, tol_px, tol_rel, conf_px, conf_rel
        self.quick_px, self.quick_rel = quick_px, quick_rel
        self.reset()

    def reset(self): self.prev = self.age = self.cand = self.pend = None

    def update(self, disp):
        """disp: float32 disparity, NaN = unknown. Returns filtered disparity."""
        if self.prev is None or self.prev.shape != disp.shape:
            self.prev, self.age = disp.copy(), np.zeros(disp.shape, np.uint8)
            self.cand, self.pend = np.full(disp.shape, np.nan, np.float32), np.zeros(disp.shape, np.uint8); return disp
        p = self.prev; vn, vp = np.isfinite(disp), np.isfinite(p)
        with np.errstate(invalid="ignore"):
            same = vn & vp & (np.abs(disp - p) < np.maximum(self.tol_px, self.tol_rel * p))
            diff = vn & vp & ~same
            quick = diff & (np.abs(disp - p) < np.maximum(self.quick_px, self.quick_rel * p))   # moderate change = real motion: accept at once
            diff = diff & ~quick
            agree = diff & (np.abs(disp - self.cand) < np.maximum(self.conf_px, self.conf_rel * self.cand))   # second sighting of the new value
        accept = agree | (diff & (self.pend >= 1))                      # confirmed, or disagreed twice already
        out = np.where(same, p + self.alpha * (disp - p), np.where(vn & ~vp | quick, disp, np.where(accept, disp, p)))
        hold = (~vn & vp) & (self.age < self.hold)
        out = np.where(hold, p, out); out = np.where(~vn & ~hold, np.nan, out)
        self.age = np.where(hold, self.age + 1, 0).astype(np.uint8)
        wait = diff & ~accept
        self.cand = np.where(wait, disp, np.nan).astype(np.float32); self.pend = np.where(wait, self.pend + 1, 0).astype(np.uint8)
        self.prev = out.astype(np.float32); return self.prev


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
        BS = int(os.environ.get('STEREO_BLOCK', '5'))
        mk = lambda: cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=max_disp, blockSize=BS, P1=8 * BS * BS, P2=32 * BS * BS,
            uniquenessRatio=12, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM)
        # Two horizontal strips matched in parallel (measured 99 ms -> 65 ms; 3-4 strips were slower on the Pi 5).
        self.sgbm = [mk(), mk()]; self.pool = ThreadPoolExecutor(2); self.overlap = 12
        # Reduced-resolution matching (speed): match at `scale` x the working size, with proportionally fewer disparities, then bring the disparity
        # back to full size in full-size pixel units. The cost of SGBM is ~ pixels x disparities, so 0.5 is ~7x cheaper.
        self.scale = float(os.environ.get("STEREO_SCALE", "0.5"))
        if self.scale < 0.999:
            self.nd = max(16, int(math.ceil(max_disp * self.scale / 16.0)) * 16)                    # numDisparities must be a multiple of 16
            BS2 = int(os.environ.get("STEREO_BLOCK_SMALL", "5"))
            mk2 = lambda: cv2.StereoSGBM_create(minDisparity=0, numDisparities=self.nd, blockSize=BS2, P1=8 * BS2 * BS2, P2=32 * BS2 * BS2,
                                                uniquenessRatio=12, speckleWindowSize=max(20, int(80 * self.scale ** 2)), speckleRange=2, disp12MaxDiff=1,
                                                mode=cv2.STEREO_SGBM_MODE_SGBM)
            self.sgbm_s = [mk2(), mk2()]
            # max_disp / min_depth stay as in full-resolution mode: a surface closer than the old limit is still "failed match", not an obstacle
        self.photo = os.environ.get('STEREO_PHOTO', 'none'); self.rng = np.random.RandomState(1); self.fusion = None; self.fit_prev = None; self.curve_prev = None; self.mode, self.want, self.relnet, self.fusion_error, self.dbg = 'raw', 'raw', None, None, None; self.relpool = ThreadPoolExecutor(1)
        self.tf, self.blur = TemporalFilter(), int(os.environ.get('STEREO_BLUR', '0'))          # blur: optional gaussian kernel (odd) on the matched images

    def match_small(self, gl, gr):
        """SGBM at reduced resolution -> disparity at full size in FULL-size pixel units (NaN = unknown).
        Invalid pixels are excluded when interpolating (normalised bilinear) so edges of valid regions are not smeared."""
        s = self.scale; Hf, Wf = gl.shape
        a = cv2.resize(gl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); b = cv2.resize(gr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, ov = a.shape[0], max(6, int(self.overlap * s)); mid = H // 2
        top = self.pool.submit(self.sgbm_s[0].compute, a[:mid + ov], b[:mid + ov]); bot = self.sgbm_s[1].compute(a[mid - ov:], b[mid - ov:])
        d = np.vstack([top.result()[:mid], bot[ov:]]).astype(np.float32) / 16.0
        valid = (d > 1.0) & (d < min(self.nd - 3.0, (self.max_disp - 3.0) * s))
        return np.where(valid, d / s, np.nan).astype(np.float32)                                    # small grid, FULL-size pixel units, NaN = unknown

    @staticmethod
    def upsample(ds, shape):
        """Small disparity map -> full size; invalid pixels are excluded from the interpolation (normalised bilinear) so valid regions keep sharp borders."""
        Hf, Wf = shape; valid = np.isfinite(ds).astype(np.float32)
        num = cv2.resize(np.nan_to_num(ds) * valid, (Wf, Hf), interpolation=cv2.INTER_LINEAR); den = cv2.resize(valid, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
        with np.errstate(invalid="ignore", divide="ignore"): out = num / den
        out[den < 0.75] = np.nan
        return out

    def rectify(self, left_bgr, right_bgr):
        return cv2.remap(left_bgr, *self.m1, cv2.INTER_LINEAR), cv2.remap(right_bgr, *self.m2, cv2.INTER_LINEAR)

    # ---- fusion with the NPU relative-depth net (nav/reldepth.py) ----
    FUSE_MIN_INLIER = 0.5        # below this the affine fit is not trusted -> raw stereo is used unchanged (fail-safe)
    FUSE_TOL_PX, FUSE_TOL_REL = 2.5, 0.22
    FUSE_KEEP_PX = 3000          # a disagreeing region at least this big is a real surface, not noise
    FUSE_BLEND = 1.0             # weight of the cleaned relative-depth surface where stereo agrees with it

    FUSE_BINS = 16

    def _curve(self, r, x, y, a, b):
        """relative value -> disparity as a MONOTONE piecewise-linear curve (the net is not linear in true disparity, least of all close up).
        Built from the stereo pixels near the affine fit, binned on the normalised relative axis, smoothed over time."""
        lo, hi = np.percentile(r, [1, 99]); span = max(hi - lo, 1e-6)
        u = ((x - lo) / span).clip(0, 1); near = np.abs(a * x + b - y) < np.maximum(2 * self.FUSE_TOL_PX, 0.45 * y)
        edges = np.linspace(0, 1, self.FUSE_BINS + 1); idx = np.minimum((u * self.FUSE_BINS).astype(int), self.FUSE_BINS - 1)
        cen = 0.5 * (edges[1:] + edges[:-1]); val = np.full(self.FUSE_BINS, np.nan)
        for k in range(self.FUSE_BINS):
            sel = near & (idx == k)
            if sel.sum() >= 25: val[k] = np.median(y[sel])
        good = np.isfinite(val)
        if good.sum() < 4: return a * r + b
        val = np.interp(cen, cen[good], val[good]); val = np.maximum.accumulate(val)           # monotone: nearer in the net => larger disparity
        if self.curve_prev is not None: val = 0.6 * self.curve_prev + 0.4 * val
        self.curve_prev = val
        uu = ((r - lo) / span).clip(0, 1)
        return np.interp(uu, cen, val).astype(np.float32)

    def fuse(self, disp, rel):
        """disp: stereo disparity of the matched band (NaN = unknown). rel: relative inverse depth map (any size, higher = nearer).
        1. fit disp ~ a*rel + b robustly (RANSAC) -> metric scale for the clean surfaces of the net
        2. drop stereo pixels that disagree with that surface (speckle, edge strips, mismatches)
        3. keep the rest, blended with the surface (edge-sharp, jitter-free); fill holes next to supported pixels with a locally corrected surface
        Returns (disp_out, info). On any doubt returns disp untouched."""
        info = dict(ok=False, inlier=0.0, a=0.0, b=0.0, dropped=0.0, filled=0.0)
        h, w = disp.shape
        r = cv2.resize(rel.astype(np.float32), self.size, interpolation=cv2.INTER_LINEAR)[self.y0:self.y0 + h]     # rel covers the whole frame; disp only the matched band
        m = np.isfinite(disp); idx = np.flatnonzero(m.ravel())
        if len(idx) < 1500: return disp, info
        if len(idx) > 6000: idx = self.rng.choice(idx, 6000, replace=False)       # the fit needs a sample, not every pixel (176 ms -> a few ms)
        x, y = r.ravel()[idx], disp.ravel()[idx]; rs = self.rng; best, ab = 0.0, None
        wts = 1.0 + 2.0 * (y > 15)
        i = rs.randint(0, len(x), (120, 2))
        for p, q in i:
            dx = x[p] - x[q]
            if abs(dx) < 1e-3 * (np.ptp(x) + 1e-6): continue
            a = (y[p] - y[q]) / dx; b = y[p] - a * x[p]
            if a <= 0: continue
            hit = np.abs(a * x + b - y) < np.maximum(self.FUSE_TOL_PX, self.FUSE_TOL_REL * y)
            inl = float((hit * wts).sum() / wts.sum())          # near pixels count 3x: the far wall must not decide the fit
            if inl > best: best, ab = inl, (a, b)
        # keep the previous scale while it still explains the stereo about as well (hysteresis): a fit that wobbles every frame would make the map flicker
        if self.fit_prev is not None:
            pa, pb = self.fit_prev; hit = np.abs(pa * x + pb - y) < np.maximum(self.FUSE_TOL_PX, self.FUSE_TOL_REL * y)
            if float((hit * wts).sum() / wts.sum()) >= best - 0.06: ab, best = (pa, pb), float((hit * wts).sum() / wts.sum())
            elif ab is not None: ab = (0.5 * pa + 0.5 * ab[0], 0.5 * pb + 0.5 * ab[1])
        info.update(inlier=best)
        if ab is None or best < self.FUSE_MIN_INLIER: self.fit_prev = None; return disp, info
        self.fit_prev = ab
        a, b = ab
        pred = self._curve(r, x, y, a, b)                 # surface in disparity units (monotone curve, learned per frame, smoothed over time)
        with np.errstate(invalid="ignore"):
            ok = m & (np.abs(disp - pred) < np.maximum(self.FUSE_TOL_PX, self.FUSE_TOL_REL * np.maximum(pred, 1.0)))
        # local metric correction of the surface from the agreeing pixels (normalised box filter)
        wgt = ok.astype(np.float32); ratio = np.where(ok, disp / np.maximum(pred, 1.0), 0).astype(np.float32)
        k = (31, 31); sw = cv2.boxFilter(wgt, -1, k); sr = cv2.boxFilter(ratio, -1, k)
        corr = np.where(sw > 0.05, sr / np.maximum(sw, 1e-3), 1.0).clip(0.6, 1.6)
        surf = pred * corr
        # a big coherent mass that disagrees with the surface is kept as measured: real near obstacles are exactly that (the net is least reliable close up);
        # only scattered mismatches (speckle, edge strips) are dropped
        bad = cv2.morphologyEx((m & ~ok).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n_cc, lab, st, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
        big = np.isin(lab, [i for i in range(1, n_cc) if st[i, cv2.CC_STAT_AREA] >= self.FUSE_KEEP_PX]) & m & ~ok
        out = np.full_like(disp, np.nan); out[big] = disp[big]
        out[ok] = (1 - self.FUSE_BLEND) * disp[ok] + self.FUSE_BLEND * surf[ok]
        hole = ~m & (sw > 0.25) & (surf > 2.0) & (surf < self.max_disp - 4)
        out[hole] = surf[hole]
        info.update(ok=True, a=float(a), b=float(b), dropped=float((m & ~ok).sum() / max(m.sum(), 1)), filled=float(hole.mean()))
        return out, info

    def equalise(self, gl, gr):
        """The two cameras expose independently (they differed by 6-20% and jumped at different moments); SGBM's cost is raw intensity difference, so
        a brightness mismatch changes the matches from frame to frame. Scale the right image to the left one: 'global' = one gain, 'local' = smooth gain map."""
        if self.photo == "global":
            g = float(gl.mean()) / max(float(gr.mean()), 1.0); return np.clip(gr.astype(np.float32) * g, 0, 255).astype(np.uint8)
        sl = cv2.resize(gl, (gl.shape[1] // 8, gl.shape[0] // 8), interpolation=cv2.INTER_AREA).astype(np.float32) + 4.0
        sr = cv2.resize(gr, (gr.shape[1] // 8, gr.shape[0] // 8), interpolation=cv2.INTER_AREA).astype(np.float32) + 4.0
        gain = cv2.resize(cv2.GaussianBlur(sl / sr, (0, 0), 2.0), (gr.shape[1], gr.shape[0]), interpolation=cv2.INTER_LINEAR).clip(0.5, 2.0)
        return np.clip(gr.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def set_mode(self, mode):
        """'raw' = stereo only (default, the validated path); 'fusion' = stereo + NPU relative depth. Returns the mode actually in force."""
        if mode == "fusion" and self.relnet is None: self.fusion_error = "relative-depth net not loaded"; mode = "raw"
        if mode != self.mode: self.tf.reset(); self.fit_prev = self.curve_prev = None       # different statistics: do not mix the two histories
        self.mode = mode; return mode

    def compute(self, left_bgr, right_bgr, rel=None):
        """Frames must already be self.size. Returns (depth_m HxW float32 with NaN where unknown, rectified left)."""
        if self.want != self.mode: self.set_mode(self.want)        # applied between frames, never from the web thread mid-frame
        l, r = self.rectify(left_bgr, right_bgr)
        relf = self.relpool.submit(self.relnet.infer, l) if (self.mode == 'fusion' and self.relnet is not None and rel is None) else None
        gl = cv2.cvtColor(l[self.y0:self.y1], cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r[self.y0:self.y1], cv2.COLOR_BGR2GRAY)
        if self.photo != "none": gr = self.equalise(gl, gr)
        if self.blur: gl, gr = cv2.GaussianBlur(gl, (self.blur, self.blur), 0), cv2.GaussianBlur(gr, (self.blur, self.blur), 0)
        tf_done = False
        if self.scale < 0.999:
            disp = self.match_small(gl, gr)
            if self.mode != "fusion" and rel is None and self.tf is not None:              # raw mode: filter on the small grid (4x fewer pixels), then upsample
                disp = self.tf.update(disp); tf_done = True
            disp = self.upsample(disp, gl.shape)
        else:
            H, ov = gl.shape[0], self.overlap; mid = H // 2
            top = self.pool.submit(self.sgbm[0].compute, gl[:mid + ov], gr[:mid + ov])
            bot = self.sgbm[1].compute(gl[mid - ov:], gr[mid - ov:])
            disp = np.vstack([top.result()[:mid], bot[ov:]]).astype(np.float32) / 16.0
            disp[disp <= 1.0] = np.nan
        disp[disp >= self.max_disp - 3.0] = np.nan          # pinned at the search limit (~0.4 m) = failed match, not a surface (22% of 'obstacles' on the first 8 test walks)
        self.fusion = None; self.dbg = None
        if rel is None and self.mode == "fusion" and self.relnet is not None:
            try: rel = relf.result(timeout=1.0)                       # started before the stereo matching: the NPU works while the CPU matches
            except Exception as e:                       # fail loudly AND safely: plain stereo from this frame on
                self.fusion_error = f"{type(e).__name__}: {e}"; self.want = "raw"; self.set_mode("raw"); rel = None
        if rel is not None:
            raw_disp = disp
            disp, self.fusion = self.fuse(disp, rel)
            self.dbg = (raw_disp, rel)          # for the dashboard's raw / neural panels (references only, nothing is copied)
        if self.tf is not None and not tf_done: disp = self.tf.update(disp)
        depth = np.full(self.size[::-1], np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth[self.y0:self.y1] = self.f * self.B / disp
        self.rect_right = r                                 # kept for the evaluation views
        return depth, l
