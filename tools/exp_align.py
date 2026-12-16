"""Experiment: is the left/right pair vertically misaligned after rectification, frame by frame, and does correcting it fix the near-looking trees?
usage (wls_venv on the 20-core machine): exp_align.py <walk_dir> [step]"""
import sys, os, glob, numpy as np, cv2
sys.path.insert(0, os.path.expanduser("~/openvest_offline")); from nav.depth import StereoDepth
wd = sys.argv[1].rstrip("/"); step = int(sys.argv[2]) if len(sys.argv) > 2 else 10; B = 0.06
g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def offsets(rl, rr):
    gl, gr = g(rl), g(rr); f = dis.calc(gl, gr, None); tex = cv2.Laplacian(gl, cv2.CV_32F); m = np.abs(tex) > 6
    fy = f[..., 1][m]; fx = f[..., 0][m]; return float(np.median(fy)), float(np.percentile(np.abs(fy - np.median(fy)), 75)), float(np.median(fx)), [float(-v) for v in np.percentile(fx, [5, 50, 95])]
def shift_raw(img, dx, dy): return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
ids = sorted(int(os.path.basename(p)[:6]) for p in glob.glob(wd + "/left/*.jpg")); ids = ids[::step] if step > 0 else []
for extra in (100, 200, 367, 371, 437, 307, 312): 
    if extra not in ids: ids.append(extra)
res = {}; base = StereoDepth(size=(656, 492), rows=(0.12, 1.0))
for i in sorted(ids):
    L = cv2.imread(f"{wd}/left/{i:06d}.jpg"); R = cv2.imread(f"{wd}/right/{i:06d}.jpg"); rl, rr = base.rectify(L, R); dy, spread, dx, dp = offsets(rl, rr); res[i] = dy
    row = f"{i} dy_flow {dy:+.2f}px (spread {spread:.2f}) disparity p5/p50/p95 {dp[0]:+.1f}/{dp[1]:+.1f}/{dp[2]:+.1f}"
    if i in (100, 200, 367, 371, 437, 307, 312):
        out = []
        for tag, sx, sy in (("as-is", 0.0, 0.0), ("fix up/down only", 0.0, -dy), ("fix up/down + sideways", min(dp[0], 0.0), -dy)):
            sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); dep, _ = sd.compute(L, shift_raw(R, sx, sy) if (sx or sy) else R); ok = np.isfinite(dep)
            out.append(f"{tag}: {100*ok.mean():.0f}% valid, {100*np.mean(dep[ok] < 2):.0f}% of those <2m")
        row += " | " + " | ".join(out)
    print(row, flush=True)
a = np.array(list(res.values())); print("dy over", len(a), "frames: mean %+.2f  std %.2f  min %+.2f  max %+.2f  share with |dy|>1px: %.0f%%" % (a.mean(), a.std(), a.min(), a.max(), 100 * (np.abs(a) > 1).mean()))
