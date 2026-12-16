"""Adds 'raw stereo full-size + smoothing' (SGBM matched at full 656x492, then edge-aware weighted-least-squares filter guided by the left picture) to every frame of the /comparison page.
usage (wls_venv, opencv-contrib): add_wls.py <walk_dir> <comparison_dir>   (frame list from stats.json; writes <id>_wls.jpg, edits index.html)"""
import sys, os, re, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
wd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); DMIN, DMAX, B = 0.4, 10.0, 0.06
rows = json.load(open(out + "/stats.json")); html = open(out + "/index.html").read(); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); nd, bs = 80, 5
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
for r in rows:
    i = r["i"]; rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); y0, y1 = sd.y0, sd.y1
    rl, rr = rl[y0:y1], rr[y0:y1]; gl, gr = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (rl, rr))
    ml = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs, uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    dl = ml.compute(gl, gr); dr = cv2.ximgproc.createRightMatcher(ml).compute(gr, gl)
    w = cv2.ximgproc.createDisparityWLSFilter(ml); w.setLambda(8000.0); w.setSigmaColor(1.5); d = w.filter(dl, rl, disparity_map_right=dr).astype(np.float32) / 16.0
    ok = (d > 1) & (d < 77)          # no confidence thresholding: everything the smoothing filter produces is shown
    r["valid_wls_all"] = float(100 * ((d > 1) & (d < 77)).mean()); depth = np.where(ok, sd.f * B / np.maximum(d, 1e-3), np.nan)
    t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
    cv2.imwrite(f"{out}/{i:06d}_wls.jpg", banner(im, "raw stereo full-size + smoothing"), [cv2.IMWRITE_JPEG_QUALITY, 88]); r["valid_wls"] = float(100 * ok.mean())
    if f"{i:06d}_wls.jpg" not in html: html = re.sub(rf"(<a href={i:06d}_pc\.jpg)", rf"<a href={i:06d}_wls.jpg target=_blank><img loading=lazy src={i:06d}_wls.jpg></a>\1", html, count=1)
    print(i, f"valid {r['valid_wls']:.0f}%", flush=True)
html = html.replace("(same matcher at full size, then an edge-aware filter that fills gaps: filled areas are guesses, not measurements)", "(same matcher at full size, then an edge-aware filter; filled-in areas are guesses, not measurements)")
html = html.replace("<b>raw stereo (what the vest actually uses, no RAFT)</b>,", "<b>raw stereo (what the vest actually uses, no RAFT)</b>, <b>raw stereo full-size + smoothing</b> (same matcher at full size, then an edge-aware filter that fills gaps: filled areas are guesses, not measurements),", 1)
open(out + "/index.html", "w").write(html); json.dump(rows, open(out + "/stats.json", "w")); print("done")
