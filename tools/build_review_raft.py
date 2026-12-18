#!/usr/bin/env python3
"""Build the data behind the web page /review from RAFT-Stereo, for the exposure-capped walks only.
The prediction is RAFT's: the vest's own logic (cue finder, level, arbiter) is run on RAFT depth, blur gate off.  A frame where that makes a sound is RAFT POSITIVE and, as agreed, is taken as ground-truth positive,
so every one starts as TP.  The person then marks each frame 'Prediction right' / 'Prediction wrong' on the page:  positive+wrong -> FP,  silent+wrong -> FN,  silent+right -> TN (not shown).
Only the frames RAFT was run on (every frame, odd and even) are listed; blurred frames are tagged 'blurred'.  Raw stereo is not used.
usage (on the 20-core PC):  build_review_raft.py <walk> [<walk> ...]   then   build_review_raft.py --merge
Output: captures/review/<walk>/<cls>_<frame>.jpg, entry.json, captures/review/index.json, depth_tiles/<walk>/{sgbm,raft}_<frame>.jpg"""
import os, sys, json, hashlib, cv2, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
cv2.setNumThreads(int(os.environ.get("CV_THREADS", "4")))
from tools.replay import load, rerun
from nav.depth import StereoDepth, TemporalFilter
from nav.hazards import Geometry, analyse_cues
W = os.path.join(ROOT, "captures", "walks") + "/"; OUT = os.path.join(ROOT, "captures", "review") + "/"; TILES = os.path.join(ROOT, "depth_tiles") + "/"
RAFT = os.environ.get("RAFT_DIR", os.path.join(ROOT, "walkvid")) + "/"
TOL = 3


def raft_depth_cache(d, recs, sd, model="raft"):
    """RAFT disparity -> depth like nav/depth.py (same invalid limits) but WITHOUT its temporal filter (measured: the filter makes RAFT patchy; the depth videos are raw too), one array per recorded frame; a frame RAFT was not run on repeats the one before.
    Written as depth_cache_raft.npz so the vest's own replay code can use it.  Returns the set of frame ids that RAFT really covers."""
    z = np.load(RAFT + os.path.basename(d) + "_%s.npz" % model); ids = [int(i) for i in z["ids"]]; disp = z["disp"]
    assert abs(float(z["f"]) - sd.f) < 1e-6 and abs(float(z["B"]) - sd.B) < 1e-9, "focal/baseline of the RAFT file differ from the calibration in use"
    dep_of = {}
    for n, i in enumerate(ids):
        x = disp[n, sd.y0:sd.y1].astype(np.float32); x[(x <= 1.0) | (x >= sd.max_disp - 3.0) | ~np.isfinite(x)] = np.nan
        dep = np.full((492, 656), np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): dep[sd.y0:sd.y1] = sd.f * sd.B / x
        dep_of[i] = dep.astype(np.float16)
    have = sorted(dep_of); out = []; last = None
    for r in recs:
        if r["i"] in dep_of: last = dep_of[r["i"]]
        assert last is not None, "frame %d comes before the first RAFT frame" % r["i"]
        out.append(last)
    ver = hashlib.md5(open(os.path.join(ROOT, "nav", "depth.py"), "rb").read()).hexdigest()[:8]
    np.savez(d + "/depth_cache_%s.npz.tmp.npz" % model, depth=np.stack(out), ver=ver); os.replace(d + "/depth_cache_%s.npz.tmp.npz" % model, d + "/depth_cache_%s.npz" % model)
    return set(ids)


def tile(dep, path):
    """same colours as the depth videos: log scale 0.4 m (red) .. 10 m (dark blue), grey = no value"""
    d = dep.astype(np.float32); ok = np.isfinite(d) & (d > 0); v8 = ((np.log(10) - np.log(np.clip(np.where(ok, d, 10), 0.4, 10))) / (np.log(10) - np.log(0.4)) * 255).astype(np.uint8)
    im = cv2.applyColorMap(v8, cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); cv2.imwrite(path, cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])


def nearest_mask(depth, geo):
    dbg = []; cues = analyse_cues(depth, geo, None, dbg)
    if not cues: return None, None
    c, (_, mk) = min(zip(cues, dbg), key=lambda t: t[0]["dist"]); return mk, c


def build(w):
    d = W + w; meta, recs, _ = load(d); sd = StereoDepth(size=tuple(meta.get("size", (656, 492))), rows=(0.12, 1.0)); geo = Geometry(sd)
    z = np.load(RAFT + w + "_raft.npz"); last_id = int(z["ids"][-1]); recs = [r for r in recs if r["i"] <= last_id]; del z       # walk-outside: only the first 90 s were run
    rids = raft_depth_cache(d, recs, sd); n_raft = len(rids)
    os.environ["CACHE_TAG"] = "raft"; os.environ["BLUR_GATE"] = "1"; ob = rerun(d, recs, meta)             # only to learn which frames the blur check would flag (shown as a tag)
    os.environ["BLUR_GATE"] = "0"; orr = rerun(d, recs, meta)                                              # the vest logic on RAFT depth, blur gate off: this is RAFT's decision
    dr = np.load(d + "/depth_cache_raft.npz")["depth"]; ids = [r["i"] for r in recs]; ix = {i: n for n, i in enumerate(ids)}
    os.makedirs(OUT + w, exist_ok=True); os.makedirs(TILES + w, exist_ok=True); items = []; cnt = dict(TP=0, TN=0); nblur = 0
    for i in sorted(rids):
        n = ix[i]; ra = orr[n]["audio"]; pos = bool(ra); cls = "TP" if pos else "TN"; cnt[cls] += 1
        blurred = bool(ob[n].get("blurred") or ob[n].get("motion_blur")); nblur += blurred
        L = cv2.imread(f"{d}/left/{i:06d}.jpg"); R = cv2.imread(f"{d}/right/{i:06d}.jpg"); L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
        geo.set(*(orr[n]["mount"] or (1.3, 0.0))); rect, _ = sd.rectify(L, R); im = rect.copy()
        mk, _c = nearest_mask(dr[n].astype(np.float32), geo)
        if mk is not None: im[mk] = (0.4 * im[mk] + 0.6 * np.array([0, 0, 255] if pos else [0, 215, 255])).astype(np.uint8)         # red = pixels behind RAFT's sound; yellow = an obstacle candidate that did not reach a sound
        col = (0, 200, 0) if pos else (200, 200, 200)
        txt = f"RAFT {'sound ' + format(ra[0]['dist'], '.2f') + ' m' if pos else 'silent'}  #{i}" + ("  blurred" if blurred else "")
        cv2.rectangle(im, (0, 0), (656, 30), (0, 0, 0), -1); cv2.putText(im, txt, (6, 22), 0, 0.6, col, 2)
        img = f"{cls}_{i:06d}.jpg"; cv2.imwrite(OUT + w + "/" + img, cv2.resize(im, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 78]); tile(dr[n], TILES + w + f"/raft_{i}.jpg")
        items.append({"i": i, "cls": cls, "sound": pos, "dist": round(ra[0]["dist"], 2) if pos else None, "pos": ra[0]["az"] if pos else None, "blurred": blurred, "img": img})
    ent = {"walk": w, "scenario": meta.get("scenario", ""), "frames": n_raft, "last_frame": last_id, "reference": "RAFT-Stereo (offline); its positives are taken as ground truth", "counts": dict(cnt), "blurred_listed": nblur, "items": items}
    json.dump(ent, open(OUT + w + "/entry.json", "w")); print(w, "RAFT frames", n_raft, cnt, "blurred", nblur, flush=True)


def merge():
    e = [json.load(open(OUT + w + "/entry.json")) for w in sorted(os.listdir(OUT)) if os.path.exists(OUT + w + "/entry.json")]
    json.dump({"walks": e, "tolerance_frames": TOL, "note": "prediction = RAFT-Stereo (vest logic on RAFT depth); its positives are taken as ground truth until you mark them; every recorded frame"}, open(OUT + "index.json", "w")); print("merged", len(e), "walks")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--merge"]: merge()
    else:
        for w in sys.argv[1:]: build(w)
