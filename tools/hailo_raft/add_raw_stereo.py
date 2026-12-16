"""Adds the vest's raw stereo (nav/depth.py, as the vest runs it: 656x492, half-size SGBM matching) to every frame of the /comparison page.
usage: add_raw_stereo.py <walk_dir> <comparison_dir>      (reads stats.json for the frame list; writes <id>_raw.jpg, edits index.html)"""
import sys, os, re, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
wd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); DMIN, DMAX = 0.4, 10.0
rows = json.load(open(out + "/stats.json")); html = open(out + "/index.html").read()
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
for r in rows:
    i = r["i"]; sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0))            # fresh object per frame: no temporal smoothing carried over from the previous frame
    depth, _ = sd.compute(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); ok = np.isfinite(depth)
    t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
    cv2.imwrite(f"{out}/{i:06d}_raw.jpg", banner(im, "raw stereo (the vest's own matcher)"), [cv2.IMWRITE_JPEG_QUALITY, 88]); r["valid_raw"] = float(100 * ok.mean())
    html = re.sub(rf"(<a href={i:06d}_pc\.jpg)", rf"<a href={i:06d}_raw.jpg target=_blank><img loading=lazy src={i:06d}_raw.jpg></a>\1", html, count=1)
    html = html.replace(f"<span class=tag>median difference", f"<span class=tag>raw stereo: {r['valid_raw']:.0f}% of pixels have a value</span><span class=tag>median difference", 1) if False else html
    print(i, f"raw valid {r['valid_raw']:.0f}%", flush=True)
html = html.replace("Left to right: the picture,", "Left to right: the picture, <b>raw stereo (what the vest actually uses, no RAFT)</b>,", 1)
open(out + "/index.html", "w").write(html); json.dump(rows, open(out + "/stats.json", "w")); print("done")
