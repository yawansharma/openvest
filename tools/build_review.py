#!/usr/bin/env python3
"""Build the data behind the web page /review: every recorded walk is re-run through the CURRENT code and each frame is classified
   TP (sound, real obstacle near in time)   FP (sound, no obstacle within +-3 frames)   FN (obstacle, no sound within +-3 frames)   TN (neither).
Reference ('real obstacle'): walks 20261212_* use their hand-checked annotations.json; every other walk gets a NON-CAUSAL automatic reference
(5-frame median depth, level-corrected geometry, a solid mass of >= 1200 px, >= 40 px wide/tall, within 1.0 m and +-1.0 m sideways).  That reference is a
proxy, not ground truth -> the page lets a person override any frame (captures/review/marks.json).
Output: captures/review/index.json + captures/review/<walk>/<cls>_<frame>.jpg (overlay thumbnails: red = pixels that made the sound, green = reference).
usage: build_review.py [walk ...]   (default: all walks)   honours analysis_window.json"""
import os, sys, json, cv2, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from tools.replay import load, rerun
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_cues, obstacle_ok
from nav.floor import fit_ground
W = os.path.join(ROOT, "captures", "walks") + "/"; OUT = os.path.join(ROOT, "captures", "review") + "/"
TOL, CAP_TP, CAP_OTHER = 3, 40, 160
K9 = np.ones((9, 9), np.uint8)

def tag_for(w): return "fin05" if w.startswith("20261212_") else "new1"

def level(sd, depth):
    fits = []
    for k in range(0, len(depth), 8):
        m = fit_ground(depth[k].astype(np.float32), sd)
        if m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and 3 < m["pitch_deg"] < 45: fits.append(m)
    if len(fits) >= 4: return float(np.median([m["height_m"] for m in fits])), float(np.median([m["pitch_deg"] for m in fits]))
    return 1.3, 0.0

def auto_reference(depth, geo):
    ref, masks = {}, {}
    n = len(depth)
    for k in range(n):
        med = np.nanmedian(depth[max(0, k - 2):k + 3].astype(np.float32), axis=0)
        F, X, H = geo.project(med); r = np.hypot(F, X)
        m = obstacle_ok(F, X, H) & (r < 1.0) & (np.abs(X) <= 1.0) & (r > 0.45)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, K9)
        c, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); best = None
        for i in range(1, c):
            x, y, w, h, a = st[i]
            if a >= 1200 and w >= 40 and h >= 40 and (best is None or a > st[best][4]): best = i
        ref[k] = bool(best); masks[k] = (lab == best) if best else None
    return ref, masks

def main():
    walks = sys.argv[1:] or sorted(os.listdir(W)); os.makedirs(OUT, exist_ok=True); index = []
    sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd)
    for w in walks:
        d = W + w
        if not os.path.exists(d + "/decisions.jsonl"): continue
        os.environ["CACHE_TAG"] = tag_for(w); meta, recs, _ = load(d)
        lim = json.load(open(d + "/analysis_window.json"))["last_frame"] if os.path.exists(d + "/analysis_window.json") else 10 ** 9
        out = rerun(d, recs, meta); cp = d + "/depth_cache_%s.npz" % tag_for(w)
        if not os.path.exists(cp): print("no depth cache for", w, "- skipped"); continue
        depth = np.load(cp)["depth"]; ids = [o["i"] for o in out]
        hgt, pit = level(sd, depth); geo.set(hgt, pit)
        masks = {}
        if w.startswith("20261212_") and os.path.exists(d + "/annotations.json"):
            a = json.load(open(d + "/annotations.json"))["reference_m"]; ref = {k: a.get(str(i)) is not None for k, i in enumerate(ids)}; src = "hand-checked labels"
        else: ref, masks = auto_reference(depth, geo); src = "automatic reference (proxy)"
        keep = [k for k, i in enumerate(ids) if i <= lim]
        snd = {k: bool(out[k]["audio"]) for k in range(len(ids))}
        items = []
        for k in keep:
            near_s = any(snd.get(j) for j in range(max(0, k - TOL), min(len(ids), k + TOL + 1))); near_r = any(ref.get(j) for j in range(max(0, k - TOL), min(len(ids), k + TOL + 1)))
            if snd[k]: cls = "TP" if near_r else "FP"
            else: cls = "FN" if ref[k] and not near_s else "TN"
            a = out[k]["audio"]; items.append({"k": k, "i": ids[k], "cls": cls, "sound": snd[k], "ref": bool(ref[k]), "dist": round(a[0]["dist"], 2) if a else None, "pos": a[0]["az"] if a else None})
        by = {c: [x for x in items if x["cls"] == c] for c in ("TP", "FP", "FN", "TN")}
        pick = []
        for c, cap in (("FP", CAP_OTHER), ("FN", CAP_OTHER), ("TP", CAP_TP)):
            L = by[c]; step = max(1, len(L) // cap) if len(L) > cap else 1; pick += L[::step][:cap]
        os.makedirs(OUT + w, exist_ok=True)
        for x in pick:
            k = x["k"]; L = cv2.imread(f"{d}/left/{x['i']:06d}.jpg"); R = cv2.imread(f"{d}/right/{x['i']:06d}.jpg")
            L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
            rect, _ = sd.rectify(L, R); im = rect.copy(); dep = depth[k].astype(np.float32); dbg = []; cues = analyse_cues(dep, geo, None, dbg)
            if cues:
                c, (_, mk) = min(zip(cues, dbg), key=lambda t: t[0]["dist"][()] if False else t[0]["dist"]); im[mk] = (0.4 * im[mk] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            if masks.get(k) is not None:
                cn, _ = cv2.findContours(masks[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cn, -1, (0, 255, 0), 2)
            col = {"TP": (0, 200, 0), "FP": (0, 0, 255), "FN": (0, 165, 255)}[x["cls"]]
            cv2.rectangle(im, (0, 0), (656, 30), (0, 0, 0), -1); cv2.putText(im, f"{x['cls']}  #{x['i']}  " + (f"sound {x['dist']} m pos {x['pos']}" if x["sound"] else "no sound"), (6, 22), 0, 0.65, col, 2)
            x["img"] = f"{x['cls']}_{x['i']:06d}.jpg"; cv2.imwrite(OUT + w + "/" + x["img"], cv2.resize(im, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 78])
        cnt = {c: len(v) for c, v in by.items()}
        index.append({"walk": w, "scenario": meta.get("scenario", ""), "frames": len(items), "reference": src, "level": [round(hgt, 2), round(pit, 1)], "counts": cnt,
                      "items": [{k_: v for k_, v in x.items() if k_ != "k"} for x in pick]})
        print(w[9:], meta.get("scenario"), cnt, src, flush=True)
        json.dump({"walks": index, "tolerance_frames": TOL}, open(OUT + "index.json", "w"))
main()
