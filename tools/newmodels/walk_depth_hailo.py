"""Depth of every Nth frame of one or more walks with RAFT-Stereo ON THE HAILO-8 (int8, the vest's own model), on the Pi.
usage:  walk_depth_hailo.py <out_dir> <stride> <max_frames> <walk_dir> [<walk_dir> ...]
STOP the nav service first (one process at a time can own the chip), start it again afterwards.
Frames are rectified exactly as the vest does (nav.depth.StereoDepth, 656x492) and padded exactly like nav/depthfix.py (_compute_raft).
Output per walk: <out_dir>/<walk>_hailo.npz with the same layout as walk_depth.py (ids, disp (N,492,656) float16 positive disparity in full-size pixels, 0 = no value, ms, f, B),
so tools/newmodels/walk_video*.py can put it next to the PC float RAFT-Stereo and Fast-FoundationStereo."""
import os, sys, time, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "hailo_raft"))
from nav.depth import StereoDepth
from pi_raft import HailoRaft

out, stride, mx, walks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [w.rstrip("/") for w in sys.argv[4:]]
os.makedirs(out, exist_ok=True)
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); Y0, Y1 = sd.y0, sd.y1; h = Y1 - Y0; PT = (448 - h) // 2
pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im[Y0:Y1], cv2.COLOR_BGR2RGB), PT, 448 - h - PT, 8, 8, cv2.BORDER_REPLICATE)
R = HailoRaft(os.path.join(ROOT, "models", "raft_v2"), iters=7)
try:
    R.disparity(np.zeros((448, 672, 3), np.uint8), np.zeros((448, 672, 3), np.uint8))          # warm-up, not timed
    for wd in walks:
        n = len(os.listdir(wd + "/left")); ids = list(range(1, n + 1, stride))[:mx]; D, T = [], []
        for k, i in enumerate(ids):
            l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
            t0 = time.perf_counter(); d = R.disparity(pad(l), pad(r))[PT:PT + h, 8:8 + l.shape[1]]; T.append(time.perf_counter() - t0)
            full = np.zeros((492, 656), np.float32); full[Y0:Y1] = d; D.append(np.nan_to_num(full).clip(0, None).astype(np.float16))
            if k % 20 == 0: print("hailo", os.path.basename(wd), k, "/", len(ids), f"{T[-1]*1000:.0f} ms", flush=True)
        p = os.path.join(out, os.path.basename(wd) + "_hailo.npz")
        np.savez(p, ids=np.array(ids), disp=np.stack(D), ms=np.array(T) * 1000, f=sd.f, B=sd.B)
        print("saved", p, "mean ms/frame", round(1000 * float(np.mean(T[1:] or T))), flush=True)
finally: R.close()
