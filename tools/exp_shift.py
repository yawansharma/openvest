"""Compare shift estimators on a walk: old (10th percentile) vs 'leftmost dense peak of the disparity histogram'. usage: exp_shift.py <walk_dir> [step]"""
import sys, os, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from nav.depth import StereoDepth
wd = sys.argv[1].rstrip("/"); step = int(sys.argv[2]) if len(sys.argv) > 2 else 8; sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
def peak_shift(d, frac=0.02, minpix=300, lo=-32):
    v = d[np.isfinite(d)]
    if v.size < 2000: return 0.0, 0.0
    h, e = np.histogram(v, bins=np.arange(lo, 81, 1.0)); h = np.convolve(h, [1, 2, 1], "same") / 4.0; thr = max(minpix, frac * v.size)
    idx = np.where(h >= thr)[0]
    if idx.size == 0: return 0.0, 0.0
    k = idx[0]
    while k + 1 < len(h) and h[k + 1] > h[k]: k += 1          # climb to the top of that first dense peak
    return float(e[k] + 0.5), float((v < -2).mean())
m = cv2.StereoSGBM_create(minDisparity=-32, numDisparities=112, blockSize=5, P1=200, P2=800, uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
ids = sorted(int(f[:-4]) for f in os.listdir(wd + "/left") if f.endswith(".jpg")); sel = set(ids[::step]) | {307, 312, 367, 371, 437, 100, 200, 265, 185, 233, 449, 353, 369, 433}
print("frame  p10   peak  frac<-2   near%: as-is  p10-fix  peak-fix"); 
for i in sorted(sel):
    if i not in ids: continue
    rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); d = m.compute(g(rl[sd.y0:sd.y1]), g(rr[sd.y0:sd.y1])).astype(np.float32) / 16.0; d[d <= -32] = np.nan
    p10 = float(np.nanpercentile(d, 10)) if np.isfinite(d).sum() > 2000 else 0.0; p10 = p10 if p10 < -2 else 0.0; pk, fneg = peak_shift(d); pk = pk if pk < -2 else 0.0
    def near(s):
        x = d - s; ok = np.isfinite(x) & (x > 1) & (x < 77); return 100 * (ok & (x > 16.1)).sum() / max(ok.sum(), 1)
    print(f"{i:5d} {p10:6.1f} {pk:6.1f} {100*fneg:6.0f}%   {near(0):6.0f} {near(p10):7.0f} {near(pk):7.0f}", flush=True)
