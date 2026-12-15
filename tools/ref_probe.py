"""Tune the automatic reference of tools/build_review.py on a handful of frames whose right answer was judged by eye.
usage: ref_probe.py  (edit CASES / CONFIGS below)   prints, per parameter set, which frames are classified TP/FP and how many agree with the eye."""
import os, sys, json, itertools, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tools.build_review as B
cv2.setNumThreads(1)
from nav.depth import StereoDepth
from nav.hazards import Geometry
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures"); W = ROOT + "/walks/"
CASES = [("130818_walk_2", 123, 1), ("124832_walk2_bemch", 189, 1), ("124929_walk3_bench", 68, 1), ("125332_walk31_outside", 481, 1), ("125332_walk31_outside", 80, 1),
         ("134746_walk_4", 161, 1), ("135631_walk-8", 250, 1), ("130927_walk_3", 203, 1), ("134233_walk_2", 77, 1),
         ("134403_walk_3", 379, 0), ("135830_walk-9", 391, 0), ("130713_walk_ground", 409, 0), ("130927_walk_3", 219, 0), ("135332_walk-6", 111, 0), ("135332_walk-6", 114, 0), ("124638_walk", 90, 0)]
CONFIGS = [dict(), dict(r_max=1.0), dict(fill=0.2), dict(fill=0.2, persist=3), dict(fill=0.2, close=15), dict(fill=0.2, close=15, persist=3), dict(fill=0.2, overlap=8),
           dict(fill=0.2, persist=3, overlap=8, margin=12), dict(r_max=1.5, fill=0.2, persist=3)]
idx = {w["walk"][9:]: w for w in json.load(open(ROOT + "/review/index.json"))["walks"]}
sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd); data = {}
def window_depth(full, ids, k, before=9, after=8):
    """depth for frames k-before..k+after, computed from the saved images (works with or without a depth cache; ~11 ms/frame on the 20-core box)."""
    sd.tf.reset(); out = []
    for j in range(max(0, k - before), min(len(ids), k + after + 1)):
        L = cv2.imread(f"{W}{full}/left/{ids[j]:06d}.jpg"); R = cv2.imread(f"{W}{full}/right/{ids[j]:06d}.jpg"); out.append(sd.compute(L, R)[0])
    return np.stack(out), max(0, k - before)
for name in sorted({c[0] for c in CASES}):
    full = [x for x in os.listdir(W) if x.endswith(name)][0]; ids = [json.loads(l)["i"] for l in open(W + full + "/decisions.jsonl")]; data[name] = (full, ids, idx[name]["level"])
WIN = {}
def one(args):
    cfg, (name, i, want) = args
    B.P.update(dict(r_min=0.45, r_max=1.25, fill=0.35, persist=4, overlap=15, close=0, min_px=600, margin=6)); B.P.update(cfg)
    full, ids, lv = data[name]; k = ids.index(i)
    snd = json.load(open(B.OUT + full + "/sound.json"))                  # [frame, sound, dist, pos, mount] per frame, written by build_review (the geometry the vest really used)
    if (name, i) not in WIN: WIN[(name, i)] = window_depth(full, ids, k)
    z, lo = WIN[(name, i)]; mounts = [snd[j][4] for j in range(lo, lo + len(z))]
    ref, small = B.auto_reference(z, geo, mounts); kk = k - lo
    geo.set(*(mounts[kk] or (1.3, 0.0))); sm = B.sound_mask(z[kk].astype(np.float32), geo, [{"dist": snd[k][2]}] if snd[k][2] else None); rng = range(max(0, kk - 3), min(len(z), kk + 4))
    hit = sm is not None and any(small.get(j) is not None and int((sm & small[j]).sum()) >= B.P["overlap"] for j in rng)
    return (name[:6] + "#%d" % i, int(hit), want)

if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(min(20, len(CASES) * 1)) as pool:
        for cfg in CONFIGS:
            res = pool.map(one, [(cfg, c) for c in CASES]); good = sum(r[1] == r[2] for r in res)
            print(f"{good:2d}/{len(CASES)}  {cfg}  wrong: {[r[0] for r in res if r[1] != r[2]]}", flush=True)
