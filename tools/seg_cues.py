"""EXPERIMENT (offline only): obstacle cue from FastSAM segments instead of 'nearest cluster of pixels'.
For every segment: the median stereo/RAFT/... distance of ITS OWN pixels (all obstacle-like pixels inside the segment, near or far), so a few wrong-near pixels
inside a far tree do not make the tree near.  Then the same corridor / range / height rules as nav/hazards.analyse_cues, same severity ramp.
install(labels) replaces nav.hazards.analyse_cues for the replay; frame counter is advanced by nav.quality.BlurGate.update (called once per frame by replay.rerun).
env: SEG_MAXAREA (0.30 of the picture: bigger segments are walls/floor, not objects), SEG_MINFV (0.15: share of the segment that has a distance), SEG_NEED=1 (use the
same 'solid mass big enough for its distance' size limit as the current rule)."""
import os, math, json, gzip, numpy as np
import nav.hazards as H, nav.quality as Q
MAXA = float(os.environ.get("SEG_MAXAREA", 0.30)); MINFV = float(os.environ.get("SEG_MINFV", 0.15)); NEED = os.environ.get("SEG_NEED", "1") == "1"
STATS = []                                                                                  # per frame: list of segment rows


def install(labels):
    st = {"n": -1}; _upd = Q.BlurGate.update
    def upd(self, bgr): st["n"] += 1; return _upd(self, bgr)
    Q.BlurGate.update = upd

    def analyse_cues_seg(depth, geo, proj=None, dbg=None):
        F, X, Hh = proj if proj is not None else geo.project(depth)
        ok = H.obstacle_ok(F, X, Hh); inw, ahead, flank, r = H.sectors(F, X); lab = labels[max(0, st["n"])]; cues = []; rows = []; best = {}
        H_, W_ = lab.shape
        for s in np.unique(lab[lab > 0]):
            seg = lab == s; area = int(seg.sum()); p = seg & ok; n = int(p.sum())
            if n < 50: continue
            rr, x, f, hh = r[p], X[p], F[p], Hh[p]; d = float(np.median(rr)); q1, q3 = np.percentile(rr, [25, 75]); fv = n / max(1, area)
            xm, fm = float(np.median(x)), float(np.median(f)); a1, a2, a3, _ = H.sectors(np.array([[fm]]), np.array([[xm]]))
            zone = "ahead" if a2[0, 0] else ("left" if (a3[0, 0] and xm < 0) else ("right" if (a3[0, 0] and xm > 0) else "none"))
            need = int(max(H.MIN_BLOB_PX, min(H.SOLID_PX, H.SOLID_PX * (1.15 / max(d, 0.3)) ** 2))) if NEED else 0
            good = area <= MAXA * H_ * W_ and fv >= MINFV and n >= need and zone != "none" and (zone != "ahead" or d <= H.WEDGE["range_m"]) and (zone == "ahead" or d <= H.SIDE_RANGE_M + 0.3)
            rows.append([int(s), area, n, round(fv, 2), round(d, 2), round(float(q3 - q1), 2), round(xm, 2), round(fm, 2), round(float(np.median(hh)), 2), zone, bool(good)])
            if good and (zone not in best or d < best[zone][0]): best[zone] = (d, int(s), p, x, f, hh)
        for zone, (d, s, p, x, f, hh) in best.items():
            az = math.degrees(math.atan2(float(np.median(x)), float(np.median(f)))); el = math.degrees(math.atan2(float(np.median(hh)) - geo.cam_height, float(np.median(f))))
            overhead = float(np.percentile(hh, 5)) > 0.5 and float((hh < 0.6).mean()) < 0.3 and d >= 1.8
            sev = H.ramp(d, H.near_m(), H.WEDGE["range_m"]) if zone == "ahead" else H.ramp(d, H.near_m(), H.SIDE_RANGE_M + 0.3)
            cues.append({"kind": "overhead" if overhead else "obstacle", "az": az, "el": el, "dist": d, "sev": sev, "zone": zone})
            if dbg is not None: dbg.append((zone, p))
        STATS.append(rows); return cues
    H.analyse_cues = analyse_cues_seg


def save_stats(path):
    with gzip.open(path, "wt") as f: json.dump(STATS, f)
