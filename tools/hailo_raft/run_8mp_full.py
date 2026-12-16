"""Raw stereo with FULL-size matching (no half-resolution shortcut) plus an edge-aware smoothing/hole-filling step (weighted-least-squares disparity filter, guided by the left picture),
so the result is dense and smooth like RAFT's. For the 8 MP pairs at 656 / 1640 / 3280 wide.
usage (needs opencv-contrib: ~/openvest_offline/wls_venv):  run_8mp_full.py <pairs_dir> <out_dir> [sizes e.g. 656,1640,3280] [pair names ...]"""
import os, sys, glob, time, json, numpy as np, cv2
OV = os.path.expanduser("~/openvest_offline"); sys.path.insert(0, OV)
from nav.depth import StereoDepth
cv2.setNumThreads(os.cpu_count())
pairs_dir, out = sys.argv[1].rstrip("/"), sys.argv[2]; keys = (sys.argv[3] if len(sys.argv) > 3 else "656,1640,3280").split(","); only = sys.argv[4:]
SIZES = {"656": (656, 492), "1640": (1640, 1232), "3280": (3280, 2464)}; DMIN, DMAX = 0.4, 10.0; B = 0.06
BS = {"656": 5, "1640": 7, "3280": 9}
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1); cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA); return img
def colour(depth):
    ok = np.isfinite(depth); t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im, 100 * ok.mean()
def show(im, w=1312): return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA if im.shape[1] > w else cv2.INTER_NEAREST)
def to_depth(d, f, s):
    ok = (d > 1.0 * s) & (d < 77.0 * s); return np.where(ok, f * B / np.maximum(d, 1e-3), np.nan).astype(np.float32)
SD = {k: StereoDepth(size=SIZES[k], max_disp=int(round(80 * int(k) / 656.0)), rows=(0.0, 1.0)) for k in keys}
os.makedirs(out, exist_ok=True); stats = json.load(open(out + "/8mp_full_stats.json")) if os.path.exists(out + "/8mp_full_stats.json") else {}
for lp in sorted(glob.glob(pairs_dir + "/left/*.jpg")):
    name = os.path.basename(lp)[:-4]
    if only and name not in only: continue
    L8 = cv2.imread(lp); R8 = cv2.imread(lp.replace("/left/", "/right/")); stats.setdefault(name, {}); print("pair", name, flush=True)
    for k in keys:
        sz = SIZES[k]; sd = SD[k]; s = sz[0] / 656.0; l = L8 if sz[0] == 3280 else cv2.resize(L8, sz, interpolation=cv2.INTER_AREA); r = R8 if sz[0] == 3280 else cv2.resize(R8, sz, interpolation=cv2.INTER_AREA)
        rl, rr = sd.rectify(l, r); gl, gr = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (rl, rr)); nd = int(np.ceil(80 * s / 16.0)) * 16; bs = BS[k]
        mk = lambda: cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs, uniquenessRatio=10, speckleWindowSize=int(80 * s * s), speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        t0 = time.time(); ml = mk(); dl = ml.compute(gl, gr); mr = cv2.ximgproc.createRightMatcher(ml); dr = mr.compute(gr, gl); tm = time.time() - t0
        raw = np.where(dl > 0, dl / 16.0, 0).astype(np.float32); depth_raw = to_depth(raw, sd.f, s)
        t0 = time.time(); w = cv2.ximgproc.createDisparityWLSFilter(ml); w.setLambda(8000.0); w.setSigmaColor(1.5); fl = w.filter(dl, rl, disparity_map_right=dr).astype(np.float32) / 16.0; tw = time.time() - t0
        depth_w = to_depth(fl, sd.f, s); im, v = colour(depth_raw); im2, v2 = colour(depth_w)
        cv2.imwrite(f"{out}/8mp_{name}_full{k}.jpg", show(banner(im, f"raw stereo, FULL-size matching @ {sz[0]}x{sz[1]}")), [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(f"{out}/8mp_{name}_wls{k}.jpg", show(banner(im2, f"raw stereo full-size + smoothing @ {sz[0]}x{sz[1]}")), [cv2.IMWRITE_JPEG_QUALITY, 88])
        stats[name][k] = dict(valid_raw=v, valid_smooth=v2, secs_match=tm, secs_smooth=tw, nd=nd, block=bs); print(f"   {k}: match {tm:.1f}s ({v:.0f}% valid) smooth {tw:.1f}s ({v2:.0f}% valid)", flush=True)
    json.dump(stats, open(out + "/8mp_full_stats.json", "w"))
print("wrote", out)
