"""Live staircase detector (NO neural network): hand-made picture + depth features -> two tiny logistic regressions (weights in nav/stairs_model.json).
  P(staircase) from the picture + the RAFT depth map of the same frame;  P(up) given a staircase.  Runs in its own thread (~0.13 s a frame on the Pi), fed by the main loop.
The feature code is a copy of tools/newmodels/stair_label.py (tools/newmodels/stairs_parity.py checks that both give the same numbers on saved frames).
Alerting: 5-frame causal median of the probability; staircase 'on' after 3 frames above 0.5, 'off' after 3 below 0.35; direction = mean of the last 5 up-probabilities
(hysteresis 0.6 / 0.4).  Speaks on entering a staircase and when the direction changes; repeats at most every REPEAT_S while it stays in view.
Honest limits: trained on 11 recorded walks with the author's by-eye labels; ~80% frame accuracy on unseen walks, down-stairs from the top are the weakest case."""
import os, json, time, collections, warnings, numpy as np, cv2
warnings.filterwarnings("ignore")
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stairs_model.json")
Y0, H, C0, C1, BOT = 59, 492, 164, 492, 431           # matched rows start at Y0; centre columns of the v-disparity cue; "near floor" = last 60 rows
ON_P, OFF_P, ON_N, OFF_N, REPEAT_S, MIN_GAP_S = 0.5, 0.35, 3, 3, 15.0, 4.0


def prep(d):
    d = np.nan_to_num(d.astype(np.float32)); return np.where((d > 1.5) & (d < 77), d, np.nan)


def picture_feats(l_bgr, clahe):
    g = clahe.apply(cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY)); g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32); y0 = 98
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))[y0:]; gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))[y0:]
    h_dom = float(gy.sum() / (gy.sum() + gx.sum() + 1e-6))
    P = gy[:, 80:576].mean(1); P = np.convolve(P, np.ones(5) / 5, "same"); P = P - np.convolve(P, np.ones(51) / 51, "same"); sd = float(P.std()) + 1e-6
    pk = [i for i in range(6, len(P) - 6) if P[i] == P[i - 6:i + 7].max() and P[i] > 0.5 * sd]; keep = []
    for i in pk:
        if not keep or i - keep[-1] >= 8: keep.append(i)
    Pn = (P - P.mean()) / sd; ac = np.correlate(Pn, Pn, "full")[len(Pn) - 1:] / len(Pn); acf = float(ac[10:80].max())
    e = cv2.Canny(g.astype(np.uint8), 40, 120)[y0:]; L = cv2.HoughLinesP(e, 1, np.pi / 180, 40, minLineLength=80, maxLineGap=10); rows = []; nd = 0
    if L is not None:
        for x1, y1, x2, y2 in L[:, 0]:
            a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))); a = min(a, 180 - a)
            if a < 20: rows.append((y1 + y2) / 2)
            elif 25 < a < 65: nd += 1
    rows.sort(); n_hrows = 0; last = -99
    for r in rows:
        if r - last > 5: n_hrows += 1; last = r
    return [h_dom, len(keep), acf, n_hrows, nd]


def fit_plane_fraction(depth, cx, cy, f, rows=(0.55, 1.0), max_z=4.0, n_pts=2500, hyp=100, thresh=0.04, seed=0):
    """Share of the lower-image points that lie on one plane (RANSAC on a random sample, all hypotheses scored in one matrix product).  0.0 if no plane / too few points."""
    h, w = depth.shape; r0, r1 = int(rows[0] * h), int(rows[1] * h); z = depth[r0:r1]; v, u = np.nonzero(np.isfinite(z) & (z < max_z) & (z > 0.3))
    if len(v) < 400: return 0.0
    rng = np.random.default_rng(seed)
    if len(v) > n_pts: k = rng.choice(len(v), n_pts, replace=False); v, u = v[k], u[k]
    zz = z[v, u]; P = np.stack([(u - cx) / f * zz, (v + r0 - cy) / f * zz, zz], 1).astype(np.float32)
    T = P[rng.integers(0, len(P), (hyp, 3))]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nn = np.linalg.norm(N, axis=1); g = nn > 1e-6; N = N[g] / nn[g, None]; N[N[:, 1] < 0] *= -1
    if len(N) == 0: return 0.0
    Dd = np.einsum("ij,ij->i", N, T[g][:, 0]); fr = float((np.abs(P @ N.T - Dd) < thresh).sum(0).max() / len(P))
    return 0.0 if fr < 0.25 else fr


def vdisp_cue(D):
    sub = D[:, C0:C1]; rows = np.arange(Y0, H); mode = np.full(H, np.nan)
    for r in rows:
        x = sub[r][np.isfinite(sub[r])]
        if len(x) < 30: continue
        h, e = np.histogram(x, bins=np.arange(1.5, 77.5, 0.5)); k = int(h.argmax())
        if h[k] >= 0.12 * len(x): mode[r] = e[k] + 0.25
    rb = np.arange(440, H); mb = mode[440:H]; ok = np.isfinite(mb); out = (0.0, 0.0, 0)
    if ok.sum() < 25: return out
    x, y = rb[ok], mb[ok]; sl = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(0, len(x), 3) for j in range(i + 3, len(x), 3) if x[j] != x[i]]
    a = float(np.median(sl)); b = float(np.median(y - a * x)); mad = float(np.median(np.abs(y - (a * x + b))))
    if a <= 0.01 or mad > 0.9: return out
    pred = a * np.arange(H) + b; sel = np.arange(110, 432); dv = mode[sel] - pred[sel]; use = np.isfinite(dv) & (pred[sel] > 3.0) & (mode[sel] > 4.0)
    if use.sum() < 20: return out
    d = dv[use]; run = 0; risers = 0
    for r in range(110, 432):
        if np.isfinite(mode[r]) and np.isfinite(mode[r + 3]) and mode[r] - pred[r] > 1.5 and abs(mode[r] - mode[r + 3]) < 0.4: run += 1
        else:
            if run >= 5: risers += 1
            run = 0
    if run >= 5: risers += 1
    return (round(float((d > 1.5).mean()), 2), round(float((d < -1.5).mean()), 2), risers)


def depth_feats(disp, cx, cy, f, B):
    D = prep(disp); c0, c1 = 100, 556; sub = D[:, c0:c1]; ys = np.arange(100, 489)
    d3 = sub[ys + 3] - sub[ys]; ok = np.isfinite(d3); jump = (np.abs(d3) > 0.8) & ok; frac = jump.sum(1) / np.maximum(ok.sum(1), 1); frac[ok.sum(1) < 60] = 0
    fs = np.convolve(frac, np.ones(5) / 5, "same"); pk = [i for i in range(5, len(fs) - 5) if fs[i] == fs[i - 5:i + 6].max() and fs[i] > 0.25]; keep = []
    for i in pk:
        if not keep or i - keep[-1] >= 8: keep.append(i)
    depth = np.full((492, 656), np.nan, np.float32); depth[np.isfinite(D)] = f * B / D[np.isfinite(D)]
    pl = fit_plane_fraction(depth, cx, cy, f)
    b = depth[BOT:, c0:c1]; bv = float(np.isfinite(b).mean()); bz = float(np.log(np.nanmedian(b))) if bv > 0.05 else np.log(30.0)
    rise, below, risers = vdisp_cue(D)
    return [len(keep), float(frac.mean()), pl, bz, bv, rise, below, risers]


class StairDetector:
    def __init__(self, sd, model_path=MODEL):
        m = json.load(open(model_path)); self.names = m["features"]; self.m_s = {k: np.array(v, np.float64) for k, v in m["stairs"].items()}; self.m_d = {k: np.array(v, np.float64) for k, v in m["up_vs_down"].items()}
        self.cx, self.cy, self.f, self.B = float(sd.cx), float(sd.cy), float(sd.f), float(sd.B); self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)); self.reset()

    def reset(self):
        self.p_hist = collections.deque(maxlen=5); self.d_hist = collections.deque(maxlen=5); self.on_n = self.off_n = 0; self.on = False; self.dir = None
        self.last_alert = 0.0; self.last_text = None; self.since = None; self.ms = 0.0; self.n = 0

    @staticmethod
    def _p(m, x): return float(1 / (1 + np.exp(-np.clip(np.r_[1.0, (x - m["mu"]) / m["sg"]] @ m["w"], -30, 30))))

    def features(self, rect_bgr, depth):
        with np.errstate(divide="ignore", invalid="ignore"): disp = np.where(np.isfinite(depth) & (depth > 0), self.f * self.B / depth, 0.0).astype(np.float32)   # back to disparity, 0 = no value (as in the training files)
        return np.array(picture_feats(rect_bgr, self.clahe) + depth_feats(disp, self.cx, self.cy, self.f, self.B), np.float64)

    def update(self, rect_bgr, depth, now=None):
        """-> dict(p, p_raw, on, dir ('up'|'down'|None), p_up, alert (text or None), ms)"""
        now = time.time() if now is None else now; t0 = time.perf_counter(); x = self.features(rect_bgr, depth); p_raw = self._p(self.m_s, x); p_up = self._p(self.m_d, x)
        self.p_hist.append(p_raw); p = float(np.median(self.p_hist)); self.n += 1
        if p > ON_P: self.on_n += 1; self.off_n = 0; self.d_hist.append(p_up)
        elif p < OFF_P: self.off_n += 1; self.on_n = 0
        alert = None; was_on = self.on
        if not self.on and self.on_n >= ON_N: self.on = True; self.since = now
        elif self.on and self.off_n >= OFF_N: self.on = False; self.dir = None; self.d_hist.clear(); self.since = None
        if self.on and self.d_hist:
            mu = float(np.mean(self.d_hist)); old = self.dir
            if self.dir is None: self.dir = "up" if mu >= 0.5 else "down"
            elif self.dir == "down" and mu > 0.6: self.dir = "up"
            elif self.dir == "up" and mu < 0.4: self.dir = "down"
            text = f"Stairs {self.dir} ahead"
            if (not was_on or self.dir != old) and now - self.last_alert >= (0 if self.dir != old and was_on else MIN_GAP_S): alert = text
            elif now - self.last_alert >= REPEAT_S: alert = text
            if alert: self.last_alert = now; self.last_text = alert
        self.ms = (time.perf_counter() - t0) * 1000
        return {"p": round(p, 3), "p_raw": round(p_raw, 3), "on": self.on, "dir": self.dir if self.on else None, "p_up": round(p_up, 3), "alert": alert, "ms": round(self.ms), "n": self.n}
