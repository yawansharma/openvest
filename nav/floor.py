"""Floor hazards (steps, stairs, drop-offs) + self-levelling of camera tilt/height from the visible floor."""
import json, math, os
import numpy as np
from nav.hazards import sigma_h

MOUNT_FILE = os.path.join(os.path.dirname(__file__), "mount.json")
PATH_HALF = 0.45
MIN_PTS = 50


def load_mount():
    try: return json.load(open(MOUNT_FILE))
    except Exception: return None


def save_mount(m): json.dump(m, open(MOUNT_FILE, "w"))


def fit_ground(depth, sd, rows=(0.55, 1.0), max_z=4.0, iters=300, thresh=0.04, seed=0):
    """RANSAC plane through the floor in the lower image rows. Returns dict(height_m, pitch_deg, roll_deg, inlier_frac) or None.
    Camera frame: x right, y down, z forward. Floor plane n.P = H with unit n, ny>0:  pitch = atan2(nz, ny), height = H."""
    h, w = depth.shape
    v, u = np.mgrid[int(rows[0] * h):int(rows[1] * h), 0:w]
    z = depth[int(rows[0] * h):int(rows[1] * h)]
    m = np.isfinite(z) & (z < max_z) & (z > 0.3)
    z, u, v = z[m], u[m].astype(np.float32), v[m].astype(np.float32)
    if z.size < 400: return None
    P = np.stack([(u - sd.cx) / sd.f * z, (v - sd.cy) / sd.f * z, z], 1)
    rng = np.random.default_rng(seed); best, best_in = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-6: continue
        n /= nn
        if n[1] < 0: n = -n
        d = float(n @ a)
        cnt = int((np.abs(P @ n - d) < thresh).sum())
        if cnt > best_in: best, best_in = (n, d), cnt
    if best is None or best_in / len(P) < 0.25: return None
    n, d = best
    inl = np.abs(P @ n - d) < thresh                     # refine on inliers (least squares)
    Q = P[inl]; c0 = Q.mean(0); _, _, vt = np.linalg.svd(Q - c0, full_matrices=False); n = vt[2]
    if n[1] < 0: n = -n
    d = float(n @ c0)
    return {"height_m": round(d, 3), "pitch_deg": round(math.degrees(math.atan2(n[2], n[1])), 1),
            "roll_deg": round(math.degrees(math.atan2(n[0], n[1])), 1), "inlier_frac": round(best_in / len(P), 2)}


def analyse_floor(depth, geo, bin_m=0.25, f_range=(0.7, 3.2), proj=None):
    """-> dict(step_up=(dist,height)|None, drop=(dist,depth_below)|None, stairs=bool) along the walking corridor."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = np.isfinite(F) & (np.abs(X) < PATH_HALF) & (F > f_range[0]) & (F < f_range[1]) & (Hh > -1.2) & (Hh < 1.0)
    out = {"step_up": None, "drop": None, "stairs": False}
    if ok.sum() < 3 * MIN_PTS: return out
    f, hh = F[ok], Hh[ok]
    edges = np.arange(f_range[0], f_range[1] + bin_m, bin_m); prof = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (f >= a) & (f < b)
        prof.append((a + bin_m / 2, float(np.median(hh[s]))) if s.sum() >= 15 else None)
    pts = [p for p in prof if p]
    if len(pts) < 3: return out
    base = 0.0                                                          # floor level from the self-levelled mount geometry
    for dist, h in pts[2:]:
        rel = h - base
        if rel > max(0.10, 2.0 * sigma_h(dist)) and out["step_up"] is None: out["step_up"] = (dist, rel)
        if rel < -max(0.12, 2.2 * sigma_h(dist)) and out["drop"] is None: out["drop"] = (dist, -rel)
    hs = [h for _, h in pts]
    out["stairs"] = (sum(1 for a, b in zip(hs, hs[1:]) if abs(b - a) > 0.08) >= 2) and (max(hs) - min(hs) > 0.25)
    return out
