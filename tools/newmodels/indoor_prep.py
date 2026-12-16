"""Indoor frames for the new stereo networks.  Run on the 20-core PC (wls_venv).  usage: indoor_prep.py <walks_dir> <out_dir>
Picks a few frames from the indoor office walks, writes <out_dir>/inputs_indoor.npz (same layout as inputs.npz; ids = 9W0000+frame, W = walk number) and
<id>_left.jpg + <id>_raw.jpg (the vest's own matcher, half-size SGBM, fresh object per frame) for the page."""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
W, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); SET = sys.argv[3] if len(sys.argv) > 3 else "indoor"; os.makedirs(out, exist_ok=True); DMIN, DMAX = 0.4, 10.0
PICK = [(91, "20261212_184429_walk", [22, 86, 150]), (92, "20261212_185315_walk", [5, 19, 33]), (93, "20261212_185446_walk", [7, 27, 46]), (94, "20261212_185506_walk", [10, 38]), (95, "20261213_182638_still_chair", [9, 33])]
if SET == "corridor":
    PICK = [(96, "20261214_130239_walk_os", [29, 107, 249]), (97, "20261214_130353_walk_os_1", [93, 155]), (98, "20261214_130713_walk_ground", [148, 346, 444]), (99, "20261214_130818_walk_2", [83, 194]), (100, "20261214_135332_walk-6", [19, 71, 164, 211]), (101, "20261214_135539_walk-7", [120, 168])]
ids, L, R = [], [], []; LAB = {}
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
for k, w, frames in PICK:
    for f in frames:
        i = k * 10000 + f; lb, rb = cv2.imread(f"{W}/{w}/left/{f:06d}.jpg"), cv2.imread(f"{W}/{w}/right/{f:06d}.jpg")
        sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); l, r = sd.rectify(lb, rb); ids.append(i); LAB[i] = f"{w[-13:]}, frame {f}"; L.append(cv2.cvtColor(l, cv2.COLOR_BGR2RGB)); R.append(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
        cv2.imwrite(f"{out}/{i:06d}_left.jpg", banner(l, f"original left (rectified) - {w[-13:-5]} frame {f}"), [cv2.IMWRITE_JPEG_QUALITY, 90])
        sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); depth, _ = sd.compute(lb, rb); ok = np.isfinite(depth)
        t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1); im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
        cv2.imwrite(f"{out}/{i:06d}_raw.jpg", banner(im, "raw stereo (the vest's own matcher)"), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(i, f"{100*ok.mean():.0f}% valid", flush=True)
import json; json.dump(LAB, open(f"{out}/labels_{SET}.json", "w")); np.savez(f"{out}/inputs_{SET}.npz", ids=np.array(ids), left=np.stack(L), right=np.stack(R), f=sd.f, B=sd.B, y0=sd.y0, y1=sd.y1); print("saved", len(ids))
