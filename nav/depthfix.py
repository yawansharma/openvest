"""Optional matcher upgrades, as a subclass so nav/depth.py itself stays untouched (its md5 is the depth-cache version).
Both switches are OFF by default: 'raw' stays the validated path.

 SHIFT FIX  The left/right pictures are often shifted sideways against each other (cameras free-run, the vest turns). Far things then have a NEGATIVE
            disparity, which plain SGBM (minDisparity 0) cannot match, so it is forced onto a wrong NEAR match (far trees read as near).
            Fix: search from -32 px (full-size units), measure the shift on the matcher's own output, remove it. The shift is only trusted when >= 30 % of the
            matched pixels are negative (a real scene has none); otherwise it is 0. Median of the last 3 frames. A wrong shift can only make things look
            NEARER (a false alarm, never a missed obstacle), so shift and neg_frac are logged for every frame.
 SMOOTHING  Edge-aware weighted-least-squares filter (opencv-contrib ximgproc) guided by the left picture: fills gaps and gives a smooth, RAFT-like map.
            Filled areas are guesses, not measurements."""
import math, collections, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from nav.depth import StereoDepth

NEG_FULL, GATE_PX, NEG_FRAC, PCT, MAX_SHIFT = 32, 2.0, 0.30, 10.0, 40.0     # px are FULL-size pixels (scaled to the matching grid inside)


class FixedStereoDepth(StereoDepth):
    def __init__(self, *a, fix=False, smooth=False, **k):
        super().__init__(*a, **k)
        if not hasattr(self, "nd"): self.nd = int(math.ceil(self.max_disp / 16.0)) * 16        # full-size matching (STEREO_SCALE=1) has no reduced grid: 80 disparities
        self.fix_want = self.fix_on = bool(fix); self.smooth_want = self.smooth_on = bool(smooth)
        self.raft = None; self.raft_want = self.raft_on = False; self.raft_error = None; self.raft_ms = 0.0; self._slow = 0     # raft = HailoRaft shared with the vest's chip (set by app.py)
        self.dp2 = None; self.dp2_want = self.dp2_on = False; self.dp2_error = None; self.dp2_ms = 0.0      # dp2 = DepthPro2 (one-camera metric depth, nav/depthpro.py) on the same chip (set by app.py)
        self.fix_error = None; self.shift_px = 0.0; self.neg_frac = 0.0; self._hist = collections.deque(maxlen=3)
        self.has_wls = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "createDisparityWLSFilter")
        self._m = {}; self._pool2 = ThreadPoolExecutor(2)
        if smooth and not self.has_wls: self.fix_error = "smoothing needs opencv-contrib (ximgproc)"; self.smooth_want = self.smooth_on = False

    # ---- matchers, built once per (min disparity, count) -------------------------------------------------------------------------------------------
    def _matchers(self, mind, nd):
        if (mind, nd) not in self._m:
            BS = 5; sp = max(20, int(80 * self.scale ** 2))
            mk = lambda: cv2.StereoSGBM_create(minDisparity=mind, numDisparities=nd, blockSize=BS, P1=8 * BS * BS, P2=32 * BS * BS, uniquenessRatio=12,
                                               speckleWindowSize=sp, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM)
            strips = [mk(), mk()]; whole = mk(); right = cv2.ximgproc.createRightMatcher(whole) if self.has_wls else None
            wls = None
            if self.has_wls: wls = cv2.ximgproc.createDisparityWLSFilter(whole); wls.setLambda(8000.0); wls.setSigmaColor(1.5)
            self._m[(mind, nd)] = (strips, whole, right, wls)
        return self._m[(mind, nd)]

    def _switch(self):
        if self.fix_want != self.fix_on or self.smooth_want != self.smooth_on:     # applied between frames, never from the web thread mid-frame
            self.fix_on, self.smooth_on = self.fix_want, self.smooth_want
            self.tf.reset(); self._hist.clear(); self.shift_px = 0.0; self.neg_frac = 0.0                       # different statistics: do not mix histories

    def _shift(self, raw, mind):
        """Shift (matching-grid px, <= 0) from the unfiltered disparity. 0 unless a big share of the picture is 'behind infinity'."""
        s = self.scale; v = raw[raw > mind]
        if v.size < 800: return 0.0, 0.0
        gate = GATE_PX * s; frac = float((v < -gate).mean())
        if frac < NEG_FRAC: return 0.0, frac
        p = float(np.percentile(v, PCT))
        return (max(p, -MAX_SHIFT * s) if p < -gate else 0.0), frac

    def _compute_raft(self, left_bgr, right_bgr):
        """RAFT-Stereo on the Hailo-8, one frame at a time and in step with the vest (no stale maps). ~0.35 s per frame."""
        import time
        l, r = self.rectify(left_bgr, right_bgr); h = self.y1 - self.y0; PT = (448 - h) // 2        # same padding as tools/hailo_raft/pi_raft.py (RAFT's InputPadder)
        pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im[self.y0:self.y1], cv2.COLOR_BGR2RGB), PT, 448 - h - PT, 8, 8, cv2.BORDER_REPLICATE)
        t = time.perf_counter(); d = self.raft.disparity(pad(l), pad(r))[PT:PT + h, 8:8 + l.shape[1]]; ms = (time.perf_counter() - t) * 1000
        self.raft_ms = ms
        disp = np.where((d > 1.0) & (d < self.max_disp - 3.0), d, np.nan).astype(np.float32)
        self.fusion = None; self.dbg = None; depth = np.full(self.size[::-1], np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): depth[self.y0:self.y1] = self.f * self.B / disp
        self.rect_right = r
        return depth, l

    def _compute_dp2(self, left_bgr, right_bgr):
        """Depth Pro 2 on the Hailo-8: metric depth from the left picture alone. The right picture is only rectified for the debugging views."""
        import time
        l, r = self.rectify(left_bgr, right_bgr); self.rect_right = r; self.fusion = None; self.dbg = None
        t = time.perf_counter(); inv = self.dp2.inverse(l); self.dp2_ms = (time.perf_counter() - t) * 1000
        k = self.f / self.size[0]; inv = cv2.resize(inv, self.size, interpolation=cv2.INTER_LINEAR)[self.y0:self.y1]
        depth = np.full(self.size[::-1], np.nan, np.float32); far = self.f * self.B                         # farther than stereo can see (1 px disparity) = "no value", as with RAFT
        with np.errstate(divide="ignore", invalid="ignore"): depth[self.y0:self.y1] = np.where(inv > k / far, k / inv, np.nan)
        return depth, l

    def compute(self, left_bgr, right_bgr, rel=None):
        if self.dp2_want != self.dp2_on:                                            # applied between frames, like RAFT below
            self.dp2_on = self.dp2_want and self.dp2 is not None; self.tf.reset(); self._hist.clear(); self.shift_px = 0.0; self.neg_frac = 0.0
        if self.dp2_on:
            try: self.dp2_error = None; self.raft_on = False; return self._compute_dp2(left_bgr, right_bgr)
            except Exception as e:                      # NO silent switch: no depth this frame, so the watchdog says "Depth unreliable"; tried again on the next frame
                self.dp2_error = f"{type(e).__name__}: {e}"; l, r = self.rectify(left_bgr, right_bgr); self.rect_right = r; self.fusion = None; self.dbg = None
                return np.full(self.size[::-1], np.nan, np.float32), l
        if self.raft_want != self.raft_on:                                          # applied between frames, never from the web thread mid-frame
            self.raft_on = self.raft_want and self.raft is not None; self.tf.reset(); self._hist.clear(); self.shift_px = 0.0; self.neg_frac = 0.0
        if self.raft_on:
            try: self.raft_error = None; return self._compute_raft(left_bgr, right_bgr)
            except Exception as e:                      # NO silent switch to another matcher: this frame has no depth, so the watchdog says "Depth unreliable" (spoken + pulse); RAFT is tried again on the next frame
                self.raft_error = f"{type(e).__name__}: {e}"; l, r = self.rectify(left_bgr, right_bgr); self.rect_right = r; self.fusion = None; self.dbg = None
                return np.full(self.size[::-1], np.nan, np.float32), l
        return self._compute_stereo(left_bgr, right_bgr, rel)

    def _compute_stereo(self, left_bgr, right_bgr, rel=None):
        """At STEREO_SCALE < 1 the base class calls match_small (hooked below). At full size (1.0) it never does, so the same upgrades are applied here."""
        if self.scale < 0.999: return super().compute(left_bgr, right_bgr, rel)
        self._switch()
        if not (self.fix_on or self.smooth_on) or self.mode == "fusion": return super().compute(left_bgr, right_bgr, rel)
        l, r = self.rectify(left_bgr, right_bgr)
        gl = cv2.cvtColor(l[self.y0:self.y1], cv2.COLOR_BGR2GRAY); gr = cv2.cvtColor(r[self.y0:self.y1], cv2.COLOR_BGR2GRAY)
        if self.photo != "none": gr = self.equalise(gl, gr)
        if self.blur: gl, gr = cv2.GaussianBlur(gl, (self.blur, self.blur), 0), cv2.GaussianBlur(gr, (self.blur, self.blur), 0)
        try: disp = self._match_fixed(gl, gr)
        except Exception as e:                      # fail loudly AND safely: plain stereo from the next frame on
            self.fix_error = f"{type(e).__name__}: {e}"; self.fix_want = self.fix_on = self.smooth_want = self.smooth_on = False; self.tf.reset()
            return super().compute(left_bgr, right_bgr, rel)
        if self.tf is not None: disp = self.tf.update(disp)
        disp[disp >= self.max_disp - 3.0] = np.nan; self.fusion = None; self.dbg = None
        depth = np.full(self.size[::-1], np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): depth[self.y0:self.y1] = self.f * self.B / disp
        self.rect_right = r
        return depth, l

    def match_small(self, gl, gr):
        self._switch()
        if not (self.fix_on or self.smooth_on): return super().match_small(gl, gr)
        try: return self._match_fixed(gl, gr)
        except Exception as e:                      # fail loudly AND safely: plain stereo from this frame on
            self.fix_error = f"{type(e).__name__}: {e}"; self.fix_want = self.fix_on = self.smooth_want = self.smooth_on = False; self.tf.reset()
            return super().match_small(gl, gr)

    def _match_fixed(self, gl, gr):
        s = self.scale; a = cv2.resize(gl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); b = cv2.resize(gr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mind = -int(round(NEG_FULL * s)) if self.fix_on else 0
        nd = int(math.ceil((self.nd - mind) / 16.0)) * 16
        strips, whole, right, wls = self._matchers(mind, nd)
        if self.smooth_on:                          # left and right views in parallel (the filter needs both)
            fl = self._pool2.submit(whole.compute, a, b); dr = right.compute(b, a); dl = fl.result()
        else:
            H = a.shape[0]; ov = max(6, int(self.overlap * s)); mid = H // 2
            top = self.pool.submit(strips[0].compute, a[:mid + ov], b[:mid + ov]); bot = strips[1].compute(a[mid - ov:], b[mid - ov:])
            dl = np.vstack([top.result()[:mid], bot[ov:]])
        raw = dl.astype(np.float32) / 16.0
        if self.fix_on:
            sh, self.neg_frac = self._shift(raw, mind); self._hist.append(sh); sh = float(np.median(self._hist)); self.shift_px = sh / s    # full-size px, <= 0
        else: sh = 0.0
        d = (wls.filter(dl, a, disparity_map_right=dr).astype(np.float32) / 16.0) if self.smooth_on else np.where(raw > mind, raw, np.nan)
        d = d - sh                                  # remove the sideways shift (sh <= 0, so disparities go UP)
        valid = (d > 1.0) & (d < min(self.nd - 3.0, (self.max_disp - 3.0) * s))
        return np.where(valid, d / s, np.nan).astype(np.float32)
