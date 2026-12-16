"""/comparison: under every frame, 'shift fix + smoothing' (the LIVE vest matcher, nav/depthfix.py) for the 3 frames before it, and the frame itself re-made the same way.
Frames are fed in order i-3, i-2, i-1, i to ONE matcher, so its temporal filter is warm exactly as on the vest.  usage: add_prev_fixed.py <walk_dir> <comparison_dir>"""
import sys, os, re, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depthfix import FixedStereoDepth
wd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); html = open(out + "/index.html").read(); DMIN, DMAX = 0.4, 10.0
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
def paint(depth, y0, y1, text, name):
    d = depth[y0:y1]; ok = np.isfinite(d); t = np.clip((np.log(np.where(ok, d, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); cv2.imwrite(f"{out}/{name}", banner(im, text), [cv2.IMWRITE_JPEG_QUALITY, 88])
ids = sorted({int(m) for m in re.findall(r"<b>frame (\d+)</b>", html)})
for i in ids:
    sd = FixedStereoDepth(size=(656, 492), rows=(0.12, 1.0), fix=True, smooth=True)
    for k in (3, 2, 1, 0):
        p = i - k; depth, _ = sd.compute(cv2.imread(f"{wd}/left/{p:06d}.jpg"), cv2.imread(f"{wd}/right/{p:06d}.jpg"))
        paint(depth, sd.y0, sd.y1, f"shift fix + smoothing: frame {p}" + (f" ({k} before {i}, {sd.shift_px:+.1f} px)" if k else f" (shift {sd.shift_px:+.1f} px)"), f"{p:06d}_{'fixedwls' if k == 0 else 'pfix'}.jpg")
    if f"<!--pfix{i}-->" in html: continue
    a = html.find(f"<!--prev{i}-->"); e = html.find("</div>", a) + len("</div>")
    if a < 0: print("no anchor", i); continue
    extra = "style='width:24%'" in html[a:e]
    if extra: row = f"<!--pfix{i}--><div style='margin:0 10px 10px'>previous 3 frames, shift fix + smoothing (oldest first): " + " ".join(f"<a href={i - k:06d}_pfix.jpg target=_blank><img loading=lazy src={i - k:06d}_pfix.jpg style='width:24%'></a>" for k in (3, 2, 1)) + "</div>"
    else: row = f"<!--pfix{i}--><div class=g>" + "".join(f"<a href={i - k:06d}_pfix.jpg target=_blank><img loading=lazy src={i - k:06d}_pfix.jpg></a>" for k in (3, 2, 1)) + "</div>"
    html = html[:e] + row + html[e:]; print(i, flush=True)
open(out + "/index.html", "w").write(html); print("done")
