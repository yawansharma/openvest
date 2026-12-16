"""usage (wls_venv, 20-core): exp_fix.py <walk_dir> [step]   -- per frame: shift found, share of pixels that read nearer than 2 m with plain SGBM vs fixed"""
import sys, os, glob, numpy as np, cv2
sys.path.insert(0, os.path.expanduser("~/openvest_offline")); sys.path.insert(0, os.path.expanduser("~/openvest_offline/tools"))
from nav.depth import StereoDepth; from stereo_fix import sgbm_fixed
wd = sys.argv[1].rstrip("/"); step = int(sys.argv[2]); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); B = 0.06
ids = sorted(int(os.path.basename(p)[:6]) for p in glob.glob(wd + "/left/*.jpg"))[::step]; TREE = {307, 312, 367, 371, 437}; ids = sorted(set(ids) | TREE | {100, 200})
sh = []; rows = []
for i in ids:
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); gl, gr = g(rl[sd.y0:sd.y1]), g(rr[sd.y0:sd.y1]); thr = sd.f * B / 2.0
    a, _ = sgbm_fixed(gl, gr, sideways=False); b, s = sgbm_fixed(gl, gr); a = np.where(a > 0, a, np.nan)
    na, nb = np.isfinite(a), np.isfinite(b) & (b > 1); fa, fb = 100 * np.mean(a[na] > thr), 100 * np.mean(b[nb] > thr)
    sh.append(s); rows.append((i, s, na.mean() * 100, nb.mean() * 100, fa, fb)); print(f"{i}{' (tree)' if i in TREE else ''}: shift {s:+.1f}px | plain: {100*na.mean():.0f}% valid, {fa:.0f}% near | fixed: {100*nb.mean():.0f}% valid, {fb:.0f}% near", flush=True)
sh = np.array(sh); print("frames", len(sh), "| shift applied in %d%% of frames; median of those %.1f px, worst %.1f px" % (100 * np.mean(sh < 0), np.median(sh[sh < 0]) if (sh < 0).any() else 0, sh.min()))
