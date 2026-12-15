#!/usr/bin/env python3
"""Build the data behind the web page /review: every recorded walk is re-run through the CURRENT code and each frame is classified
   TP (sound, real obstacle near in time)   FP (sound, no obstacle within +-3 frames)   FN (obstacle, no sound within +-3 frames)   TN (neither).
Reference ('real obstacle'): walks 20261212_* use their hand-checked annotations.json; every other walk gets a NON-CAUSAL automatic reference, v2:
  * 5-frame median depth, level-corrected geometry, above-floor pixels within 1.0 m and +-1.0 m sideways, opened 9x9;
  * a candidate must have a REAL-WORLD SIZE: width >= 0.18 m and height >= 0.15 m (pixel size x distance / focal length).  A phantom (blank wall / far
    corridor read as 'near') is tiny in pixels for its claimed distance -> rejected (v1 only asked for 1200 px = a 4 cm object at 0.8 m);
  * it must PERSIST: present at the same place in >= 4 of 7 neighbouring frames (flicker is not an obstacle).
A frame is TP only if the pixels that made the SOUND overlap the reference obstacle (within +-3 frames); a sound caused by something else is FP even when a
real obstacle is elsewhere in the picture (v1 only compared the times).  Still a proxy -> the page lets a person override any frame (captures/review/marks.json).
Output: captures/review/index.json + captures/review/<walk>/<cls>_<frame>.jpg (overlay thumbnails: red = pixels that made the sound, green = reference).
usage: build_review.py [walk ...]   (default: all walks)   honours analysis_window.json"""
import os, sys, json, cv2, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
cv2.setNumThreads(int(os.environ.get("CV_THREADS", "0")))      # parallel runs: 2 threads per process so many walks can run side by side without oversubscribing the cores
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

FOCAL, MIN_W_M, MIN_H_M, SMALL = 537.0, 0.18, 0.15, (164, 123)
P = dict(r_min=0.45, r_max=1.0, fill=0.35, persist=4, overlap=15, close=0, min_px=600, margin=6)      # reference parameters (tools/ref_probe.py tunes them)

def size_ok(mask, rr):
    """keep only components whose real-world width/height (from pixel size and distance) are obstacle-sized."""
    c, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8); out = np.zeros(mask.shape, bool)
    for i in range(1, c):
        x, y, w, h, a = st[i]
        if a < P['min_px'] or a < P['fill'] * w * h: continue
        d = float(np.median(rr[lab == i]))
        Hh, Ww = mask.shape; cut_x = x <= P['margin'] or x + w >= Ww - P['margin']; cut_y = y <= P['margin'] or y + h >= Hh - P['margin']          # an object cut off by the image border looks narrower/shorter than it is
        if (cut_x or w * d / FOCAL >= MIN_W_M) and (cut_y or h * d / FOCAL >= MIN_H_M): out |= lab == i
    return out

def auto_reference(depth, geo, mounts=None):
    """-> (ref[k] bool, small[k] persistent-obstacle mask at 164x123 or None). Non-causal: uses frames k-3..k+3."""
    n = len(depth); cand = []
    for k in range(n):
        geo.set(*((mounts[k] if mounts and mounts[k] else (1.3, 0.0))))                      # the geometry the vest itself used at that moment
        med = np.nanmedian(depth[max(0, k - 2):k + 3].astype(np.float32), axis=0)
        F, X, H = geo.project(med); r = np.hypot(F, X)
        m = obstacle_ok(F, X, H) & (r < P['r_max']) & (np.abs(X) <= 1.0) & (r > P['r_min'])
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, K9)
        if P['close']: m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((P['close'], P['close']), np.uint8))      # merge fragments of one big object
        m = m.astype(bool); m = size_ok(m, np.where(np.isfinite(r), r, 9.0))
        cand.append(cv2.resize(m.astype(np.uint8), SMALL, interpolation=cv2.INTER_AREA) > 0)
    ref, small = {}, {}
    for k in range(n):
        win = cand[max(0, k - 3):k + 4]; Pm = np.sum(win, axis=0) >= min(P['persist'], len(win)) if len(win) >= 4 else np.zeros(SMALL[::-1], bool)
        Pm &= cand[k]                                                       # persistent AND present in this frame
        Pm = cv2.morphologyEx(Pm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        ok = int(Pm.sum()) >= 40; ref[k] = ok; small[k] = Pm if ok else None   # 40 px at 1/4 size = 640 px full size (size_ok already checked the metres)
    return ref, small

def sound_mask(depth_k, geo, audio):
    """small-res mask of the pixels behind the sound (the nearest cue, closed 5x5), or None."""
    dbg = []; cues = analyse_cues(depth_k, geo, None, dbg)
    if not cues: return None
    c, (_, mk) = min(zip(cues, dbg), key=lambda t: abs(t[0]["dist"] - (audio[0]["dist"] if audio else t[0]["dist"])))
    mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.dilate(cv2.resize(mk, SMALL, interpolation=cv2.INTER_AREA) > 0, np.ones((5, 5), np.uint8)) if False else cv2.dilate((cv2.resize(mk, SMALL, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

def merge():
    e = {}
    try: e = {x["walk"]: x for x in json.load(open(OUT + "index.json"))["walks"]}
    except Exception: pass
    for w in sorted(os.listdir(OUT)):
        if os.path.exists(OUT + w + "/entry.json"): e[w] = json.load(open(OUT + w + "/entry.json"))
    json.dump({"walks": [e[k] for k in sorted(e)], "tolerance_frames": TOL}, open(OUT + "index.json", "w")); print("merged", len(e), "walks")

def main():
    if sys.argv[1:2] == ["--merge"]: return merge()
    walks = sys.argv[1:] or sorted(os.listdir(W)); os.makedirs(OUT, exist_ok=True)
    try: old = {x["walk"]: x for x in json.load(open(OUT + "index.json"))["walks"]}
    except Exception: old = {}
    sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd)
    for w in walks:
        d = W + w
        if not os.path.exists(d + "/decisions.jsonl"): continue
        os.environ["CACHE_TAG"] = tag_for(w); meta, recs, _ = load(d)
        lim = json.load(open(d + "/analysis_window.json"))["last_frame"] if os.path.exists(d + "/analysis_window.json") else 10 ** 9
        out = rerun(d, recs, meta); cp = d + "/depth_cache_%s.npz" % tag_for(w)
        if not os.path.exists(cp): print("no depth cache for", w, "- skipped"); continue
        depth = np.load(cp)["depth"]; ids = [o["i"] for o in out]
        mounts = [o.get('mount') for o in out]; hgt, pit = next((m for m in reversed(mounts) if m), (1.3, 0.0))
        json.dump([[o['i'], bool(o['audio']), (o['audio'][0]['dist'] if o['audio'] else None), (o['audio'][0]['az'] if o['audio'] else None), o.get('mount')] for o in out], open(OUT + w + '/sound.json', 'w')) if os.makedirs(OUT + w, exist_ok=True) is None else None
        small = {}
        if w.startswith("20261212_") and os.path.exists(d + "/annotations.json"):
            a = json.load(open(d + "/annotations.json"))["reference_m"]; ref = {k: a.get(str(i)) is not None for k, i in enumerate(ids)}; small = {}; src = "hand-checked labels"
        else: ref, small = auto_reference(depth, geo, mounts); src = "automatic reference v2 (proxy)"
        keep = [k for k, i in enumerate(ids) if i <= lim]
        snd = {k: bool(out[k]["audio"]) for k in range(len(ids))}
        items = []
        for k in keep:
            rng = range(max(0, k - TOL), min(len(ids), k + TOL + 1))
            near_s = any(snd.get(j) for j in rng); near_r = any(ref.get(j) for j in rng)
            if snd[k] and small:                                   # automatic reference: the SOUND's pixels must overlap a real obstacle
                geo.set(*(mounts[k] or (1.3, 0.0))); sm = sound_mask(depth[k].astype(np.float32), geo, out[k]["audio"]); hit = sm is not None and any(small.get(j) is not None and int((sm & small[j]).sum()) >= P['overlap'] for j in rng)
                cls = "TP" if hit else "FP"
            elif snd[k]: cls = "TP" if near_r else "FP"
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
            geo.set(*(mounts[k] or (1.3, 0.0))); rect, _ = sd.rectify(L, R); im = rect.copy(); dep = depth[k].astype(np.float32); dbg = []; cues = analyse_cues(dep, geo, None, dbg)
            if cues:
                c, (_, mk) = min(zip(cues, dbg), key=lambda t: t[0]["dist"][()] if False else t[0]["dist"]); im[mk] = (0.4 * im[mk] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            if small.get(k) is not None:
                big = cv2.resize(small[k].astype(np.uint8), sd.size, interpolation=cv2.INTER_NEAREST)
                cn, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cn, -1, (0, 255, 0), 2)
            col = {"TP": (0, 200, 0), "FP": (0, 0, 255), "FN": (0, 165, 255)}[x["cls"]]
            cv2.rectangle(im, (0, 0), (656, 30), (0, 0, 0), -1); cv2.putText(im, f"{x['cls']}  #{x['i']}  " + (f"sound {x['dist']} m pos {x['pos']}" if x["sound"] else "no sound"), (6, 22), 0, 0.65, col, 2)
            x["img"] = f"{x['cls']}_{x['i']:06d}.jpg"; cv2.imwrite(OUT + w + "/" + x["img"], cv2.resize(im, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 78])
        cnt = {c: len(v) for c, v in by.items()}
        old[w] = ({"walk": w, "scenario": meta.get("scenario", ""), "frames": len(items), "reference": src, "level": [round(hgt, 2), round(pit, 1)], "counts": cnt,
                      "items": [{k_: v for k_, v in x.items() if k_ != "k"} for x in pick]})
        print(w[9:], meta.get("scenario"), cnt, src, flush=True)
        if os.environ.get("REVIEW_PART"):                      # parallel mode: one process per walk, merged afterwards with --merge
            json.dump(old[w], open(OUT + w + "/entry.json", "w")); continue
        json.dump({"walks": [old[k] for k in sorted(old)], "tolerance_frames": TOL}, open(OUT + "index.json.tmp", "w")); os.replace(OUT + "index.json.tmp", OUT + "index.json")
if __name__ == "__main__": main()
