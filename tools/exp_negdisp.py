"""Experiment: does allowing NEGATIVE disparity (what a sideways left/right shift produces) stop far foliage reading as near?  usage: exp_negdisp.py <walk_dir>"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.expanduser("~/openvest_offline")); from nav.depth import StereoDepth
wd = sys.argv[1].rstrip("/"); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); B = 0.06
def run(rl, rr, mind, nd, bs=5):
    m = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=nd, blockSize=bs, P1=8*bs*bs, P2=32*bs*bs, uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(g(rl), g(rr)).astype(np.float32) / 16.0; return np.where(d > mind, d, np.nan)
for i in (100, 200, 371, 307, 312, 367, 437):
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); rl, rr = rl[sd.y0:sd.y1], rr[sd.y0:sd.y1]
    out = []
    for tag, mind, nd in (("min 0 (vest)", 0, 80), ("min -16", -16, 96), ("min -32", -32, 112)):
        d = run(rl, rr, mind, nd); ok = np.isfinite(d); near = ok & (d > sd.f * B / 2.0)          # nearer than 2 m
        out.append(f"{tag}: {100*ok.mean():.0f}% valid, {100*near.sum()/max(ok.sum(),1):.0f}% near(<2m), {100*np.mean(d[ok] < -1) if ok.any() else 0:.0f}% negative")
    print(i, " | ".join(out), flush=True)
