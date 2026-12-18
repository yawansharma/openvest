"""Run the NPU relative-depth net (Depth Anything V2 small, Hailo-8) over recorded walks and cache the result, so the 20-core box can evaluate fusion
rules offline.  PI ONLY (needs the Hailo; stop the nav service first: it owns the device).
usage: neural_cache.py walk [walk ...]   -> captures/neural/<walk>.npz  (ids, rel: n x 123 x 164 float16, higher = nearer, per-frame arbitrary scale)"""
import os, sys, json, time, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth
from nav.reldepth import RelDepth
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures"); OUT = W + "/neural/"; os.makedirs(OUT, exist_ok=True)
sd = StereoDepth(rows=(0.12, 1.0)); net = RelDepth()
for w in sys.argv[1:]:
    d = f"{W}/walks/{w}"; ids = [json.loads(l)["i"] for l in open(d + "/decisions.jsonl")]; ids = [i for i in ids if i <= int(os.environ.get("MAXID", 10**9))]; rel = []; t0 = time.time()
    for i in ids:
        L = cv2.imread(f"{d}/left/{i:06d}.jpg"); R = cv2.imread(f"{d}/right/{i:06d}.jpg")
        L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
        l, _ = sd.rectify(L, R); rel.append(cv2.resize(net.infer(l), (164, 123), interpolation=cv2.INTER_AREA).astype(np.float16))
    np.savez(OUT + w + ".npz", ids=np.array(ids), rel=np.stack(rel)); print(w, len(ids), "frames %.0f s" % (time.time() - t0), flush=True)
net.close()
