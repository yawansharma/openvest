"""Collect per-cue appearance statistics (where in the image, how big, how bright/textured) over recorded walks, to find rules that separate real
obstacles from stereo phantoms.  usage: cuestats.py out.npz walk [walk ...]   (labels from annotations.json when present)"""
import sys, os, json, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_cues
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
out, rows = sys.argv[1], []
sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd); geo.set(1.3, 0.0)
for w in sys.argv[2:]:
    sd.tf.reset(); lim = 10 ** 9
    if os.path.exists(W + w + "/analysis_window.json"): lim = json.load(open(W + w + "/analysis_window.json"))["last_frame"]
    ref = {}
    if os.path.exists(W + w + "/annotations.json"):
        a = json.load(open(W + w + "/annotations.json")); ref = {int(k): (0.0 if v is None else 1.0) for k, v in a.get("reference_m", {}).items()}      # 1 = reference obstacle, 0 = labelled clear
    for line in open(W + w + "/decisions.jsonl"):
        x = json.loads(line); i = x["i"]
        if i > lim: break
        L = cv2.imread(f"{W}{w}/left/{i:06d}.jpg"); R = cv2.imread(f"{W}{w}/right/{i:06d}.jpg")
        depth, rect = sd.compute(L, R); dbg = []; cues = analyse_cues(depth, geo, None, dbg)
        g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY); lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
        for c, (name, k) in zip(cues, dbg):
            ys, xs = np.nonzero(k); n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8)
            big = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0; v = g[k]
            rows.append((hash(w) % 10 ** 6, i, {"left": -1, "ahead": 0, "right": 1}[name], c["dist"], c["az"], c["el"], int(k.sum()), big, np.median(ys), np.percentile(ys, 90), np.percentile(ys, 10),
                         np.median(xs), float(v.mean()), float((v > 240).mean()), float(lap[k].mean()), ref.get(i, -1.0), len(x.get("audio", [])) > 0))
        if i % 100 == 0: print(w, i, flush=True)
np.save(out, np.array(rows, np.float64))
print("saved", len(rows))
