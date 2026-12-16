"""Adds 'raw stereo, sideways shift fixed' (tools/stereo_fix.py) to every frame of the /comparison page.  usage (wls_venv): add_fixed.py <walk_dir> <comparison_dir>"""
import sys, os, re, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth; from stereo_fix import sgbm_fixed
wd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); DMIN, DMAX, B = 0.4, 10.0, 0.06
rows = json.load(open(out + "/stats.json")); html = open(out + "/index.html").read(); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
for r in rows:
    i = r["i"]; sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    d, s = sgbm_fixed(g(rl[sd.y0:sd.y1]), g(rr[sd.y0:sd.y1])); ok = np.isfinite(d) & (d > 1) & (d < 77); depth = np.where(ok, sd.f * B / np.maximum(d, 1e-3), np.nan)
    t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
    cv2.imwrite(f"{out}/{i:06d}_fixed.jpg", banner(im, f"raw stereo, sideways shift fixed ({-s:.1f} px removed)"), [cv2.IMWRITE_JPEG_QUALITY, 88]); r["shift_px"] = float(s); r["valid_fixed"] = float(100 * ok.mean())
    if f"{i:06d}_fixed.jpg" not in html: html = re.sub(rf"(<a href={i:06d}_raw\.jpg)", rf"<a href={i:06d}_fixed.jpg target=_blank><img loading=lazy src={i:06d}_fixed.jpg></a>\1", html, count=1)
    print(i, f"shift {s:+.1f} valid {r['valid_fixed']:.0f}%", flush=True)
html = html.replace("<b>raw stereo (what the vest actually uses, no RAFT)</b>,", "<b>raw stereo with the sideways shift fixed</b> (new: allows for the left/right pictures being shifted sideways, which was making far trees read as near), <b>raw stereo (what the vest actually uses, no RAFT)</b>,", 1) if "sideways shift fixed" not in html else html
open(out + "/index.html", "w").write(html); json.dump(rows, open(out + "/stats.json", "w")); print("done")
