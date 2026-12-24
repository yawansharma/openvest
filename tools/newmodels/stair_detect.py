"""Two depth-only stair cues, run on the saved disparity files of the stair walks (captures/stairs_depth/<walk>_<src>.npz, src = hailo | ffs | ffsbright).
usage: stair_detect.py <src> [<src> ...]     prints a per-walk summary and writes captures/stairs_depth/detect_<src>.json (per-frame results).

1. DROP-OFF cue (stairs down, ledges): in the centre columns take the median depth of every image row.  Scanning UP from the bottom, find the first row where
   the depth jumps (>= 2.2x and >= 2 m farther than the rows just below it, or the return vanishes) while the part below the jump looks like FLOOR (disparity grows towards the
   bottom).  The distance to the edge is the depth of the last floor rows below the jump.  Needs no levelling.
2. V-DISPARITY cue (stairs up, rises, drops): per image row take the modal disparity of the centre columns (this is one column of the "v-disparity image").
   Fit the floor line d = a*row + b on the bottom rows, then compare every higher row with the line:  surfaces ABOVE the floor (closer than flat floor would be) = rise,
   BELOW it (farther) = drop.  Also count near-vertical runs (constant disparity over several rows = risers) that sit above the floor line.
Both are heuristics with hand-set thresholds; no ground truth was used to tune them."""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings("ignore")
F, B = 537.0, 0.06; FB = F * B; Y0 = 59; H = 492; C0, C1 = 164, 492; BOT = 431          # matched rows start at Y0; centre columns; "near floor" = last 60 rows


def prep(d):
    d = np.nan_to_num(d.astype(np.float32)); return np.where((d > 1.5) & (d < 77), d, np.nan)


def row_median(D, min_valid=0.25):
    sub = D[:, C0:C1]; v = np.isfinite(sub).mean(1); m = np.nanmedian(sub, axis=1); m[v < min_valid] = np.nan; return m


def drop_cue(Drow):
    """-> None or dict(row, dist, jump, kind)"""
    Z = FB / Drow
    nb = Z[BOT:]
    if np.isfinite(nb).mean() < 0.5 or not (0.5 < np.nanmedian(nb) < 3.5): return None
    for re in range(486, Y0 + 24, -1):
        below = Z[re + 1:re + 9]; above = Z[re - 8:re]
        if np.isfinite(below).sum() < 4: continue
        zb = float(np.nanmedian(below))
        if zb > 4.0: break                                    # floor already far away: no edge to report
        av = np.isfinite(above).mean(); za = float(np.nanmedian(above)) if av >= 0.5 else np.nan
        kind = None
        if np.isfinite(za) and za >= max(2.2 * zb, zb + 2.0): kind = "jump"
        elif av < 0.25 and zb < 3.0: kind = "void"
        if not kind: continue
        seg = Drow[re + 1:492]; rr = np.arange(re + 1, 492); ok = np.isfinite(seg)
        if ok.sum() < 20 or ok.sum() < 0.6 * len(seg): continue
        if np.corrcoef(rr[ok], seg[ok])[0, 1] < 0.5 or np.nanmax(seg[-10:]) - np.nanmin(seg[:10]) < 1.0: continue   # below the edge it must look like floor
        return {"row": int(re), "dist": round(zb, 2), "jump": round(za / zb, 1) if np.isfinite(za) else None, "kind": kind}
    return None


def vdisp_cue(D):
    """-> dict(fit, rise_frac, below_frac, rise_med, risers)"""
    sub = D[:, C0:C1]; rows = np.arange(Y0, H); mode = np.full(H, np.nan)
    for r in rows:
        x = sub[r][np.isfinite(sub[r])]
        if len(x) < 30: continue
        h, e = np.histogram(x, bins=np.arange(1.5, 77.5, 0.5)); k = int(h.argmax())
        if h[k] >= 0.12 * len(x): mode[r] = e[k] + 0.25
    rb = np.arange(440, H); mb = mode[440:H]; ok = np.isfinite(mb)
    out = {"fit": False, "rise_frac": 0.0, "below_frac": 0.0, "rise_med": 0.0, "risers": 0}
    if ok.sum() < 25: return out
    x, y = rb[ok], mb[ok]; sl = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(0, len(x), 3) for j in range(i + 3, len(x), 3) if x[j] != x[i]]
    a = float(np.median(sl)); b = float(np.median(y - a * x)); mad = float(np.median(np.abs(y - (a * x + b))))
    if a <= 0.01 or mad > 0.9: return out                      # disparity must grow towards the bottom, and the bottom rows must lie on a line
    pred = a * np.arange(H) + b; sel = np.arange(110, 432); dv = mode[sel] - pred[sel]; use = np.isfinite(dv) & (pred[sel] > 3.0) & (mode[sel] > 4.0)
    if use.sum() < 20: return {**out, "fit": True}
    d = dv[use]; run = 0; risers = 0; mm = mode.copy()
    for r in range(110, 432):
        if np.isfinite(mm[r]) and np.isfinite(mm[r + 3]) and mm[r] - pred[r] > 1.5 and abs(mm[r] - mm[r + 3]) < 0.4: run += 1
        else:
            if run >= 5: risers += 1
            run = 0
    if run >= 5: risers += 1
    return {"fit": True, "rise_frac": round(float((d > 1.5).mean()), 2), "below_frac": round(float((d < -1.5).mean()), 2), "rise_med": round(float(np.median(d[d > 1.5])), 1) if (d > 1.5).any() else 0.0, "risers": risers}


def run_walk(path):
    z = np.load(path); res = []
    for k in range(len(z["ids"])):
        D = prep(z["disp"][k]); res.append({"id": int(z["ids"][k]), "drop": drop_cue(row_median(D)), "v": vdisp_cue(D)})
    return res


def persist(flags, n=4, need=3):
    return [sum(flags[max(0, i - n + 1):i + 1]) >= need for i in range(len(flags))]


def summarise(res):
    d = persist([r["drop"] is not None for r in res]); up = persist([r["v"]["fit"] and r["v"]["rise_frac"] > 0.3 for r in res]); bl = persist([r["v"]["fit"] and r["v"]["below_frac"] > 0.3 for r in res])
    dd = [r["drop"]["dist"] for r, f in zip(res, d) if f and r["drop"]]
    return {"n": len(res), "drop_pct": 100 * np.mean(d), "drop_med_m": float(np.median(dd)) if dd else None, "rise_pct": 100 * np.mean(up), "below_pct": 100 * np.mean(bl), "fit_pct": 100 * np.mean([r["v"]["fit"] for r in res])}


if __name__ == "__main__":
    D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "captures", "stairs_depth")
    for src in sys.argv[1:]:
        print(f"\n== source: {src}   (% of frames the cue is on, after '3 of the last 4 frames' persistence)")
        print(f"{'walk':26s} {'type':11s} frames | DROP-OFF cue: on%  median dist | V-DISP: floor fit ok%  RISE above floor%  BELOW floor%")
        allres = {}
        for p in sorted(f for f in os.listdir(D) if f.endswith(f"_{src}.npz")):
            w = p[:-len(src) - 5]; res = run_walk(os.path.join(D, p)); allres[w] = res; s = summarise(res)
            meta = json.load(open(os.path.join(D, "..", "walks", w, "meta.json")))
            print(f"{w[9:]:26s} {meta['scenario']:11s} {s['n']:5d} | {s['drop_pct']:12.0f}  {('%.1f m' % s['drop_med_m']) if s['drop_med_m'] else '   -  ':>11s} | {s['fit_pct']:16.0f}  {s['rise_pct']:16.0f}  {s['below_pct']:12.0f}")
        json.dump(allres, open(os.path.join(D, f"detect_{src}.json"), "w"))
