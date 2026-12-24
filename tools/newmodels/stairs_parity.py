"""(1) parity: nav/stairs.py features vs the saved offline features;  (2) replay: walks through StairDetector frame by frame (live conditions: causal smoothing, alert rules).
usage: stairs_parity.py parity | replay <walk>..."""
import os, sys, json, time, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, ROOT)
from nav.depth import StereoDepth
from nav.stairs import StairDetector
OUT = f"{ROOT}/captures/stairs_labels"; DEP = f"{ROOT}/captures/stairs_depth"
img_dir = lambda w: f"{ROOT}/captures/stairs_trim/{w}" if os.path.isdir(f"{ROOT}/captures/stairs_trim/{w}") else f"{ROOT}/captures/walks/{w}"
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); det = StairDetector(sd)
def live_depth(d):          # what nav/depthfix.py::_compute_raft hands to the main loop
    d = d.astype(np.float32); disp = np.where((d > 1.0) & (d < sd.max_disp - 3.0), d, np.nan); out = np.full((492, 656), np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): out[sd.y0:sd.y1] = sd.f * sd.B / disp[sd.y0:sd.y1]
    return out
if sys.argv[1] == "parity":
    for w in ("20261220_141430_walk-1", "190006_walk-upstairs-3"):
        w = [x for x in os.listdir(f"{ROOT}/captures/walks") if x.endswith(w)][0] if not w.startswith("2026122") else w
        F = np.load(f"{OUT}/feat_{w}.npz"); z = np.load(f"{DEP}/{w}_hailo.npz"); d = img_dir(w); diffs = []
        for i in range(10, min(len(F["y"]), 60), 5):
            l, _ = sd.rectify(cv2.imread(f"{d}/left/{i:06d}.jpg"), cv2.imread(f"{d}/right/{i:06d}.jpg")); x = det.features(l, live_depth(z["disp"][i - 1])); ref = np.r_[F["pic"][i - 1], F["hailo"][i - 1]]; diffs.append(np.abs(x - ref))
        D = np.array(diffs); print(w[-22:], "max abs diff per feature:", np.round(D.max(0), 3).tolist(), "| mean", np.round(D.mean(0), 3).tolist())
else:
    lab = json.load(open(f"{OUT}/hand_labels.json"))["walks"]; tot = ok = 0
    for w in sys.argv[2:]:
        z = np.load(f"{DEP}/{w}_hailo.npz"); d = img_dir(w); m = json.load(open(f"{d}/meta.json")); dt = m["active_s"] / max(1, m["frames_saved"] - 1); det.reset(); y = lab[w]; ev = []; pr = []; ms = []; t = 1000.0
        for k in range(len(y)):
            i = k + 1; l, _ = sd.rectify(cv2.imread(f"{d}/left/{i:06d}.jpg"), cv2.imread(f"{d}/right/{i:06d}.jpg")); r = det.update(l, live_depth(z["disp"][k]), now=t + k * dt); ms.append(r["ms"]); pr.append(r["on"])
            if r["alert"]: ev.append((i, r["alert"]))
        yy = np.array(y); sel = yy >= 0; acc = ((np.array(pr)[sel]) == (yy[sel] == 1)).mean(); print(f"{w[9:]:24s} frame acc (on/off vs hand label, no smoothing delay removed) {acc:.0%} | median {np.median(ms):.0f} ms | alerts: {ev}"); tot += sel.sum(); ok += acc * sel.sum()
    print(f"pooled {ok / tot:.0%}")
