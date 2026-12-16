"""Adds a 'newer stereo networks' section to the /comparison page.  usage: add_newmodels.py <comparison_dir> <name:Label:out.npz>...
Same colours as the other panels (turbo, 0.4-10 m, depth = f*B/disparity, grey where disparity is outside 1..77 px).  Safe to re-run (the section is replaced)."""
import sys, os, re, numpy as np, cv2
out = sys.argv[1].rstrip("/"); F, B = 537.0, 0.06; DMIN, DMAX = 0.4, 10.0
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
page = next((a[7:] for a in sys.argv[2:] if a.startswith("--page=")), None); labels = next((a[9:] for a in sys.argv[2:] if a.startswith("--labels=")), None); title = next((a[8:] for a in sys.argv[2:] if a.startswith("--title=")), "Indoor office frames: newer stereo networks (CPU only, not on the Hailo)"); models = [a.split(":", 2) for a in sys.argv[2:] if not a.startswith("--")]; ids = None; stats = {}
for name, label, path in models:
    D = np.load(path); ids = [int(i) for i in D["ids"]]
    for i, d in zip(ids, D["disp"]):
        d = np.nan_to_num(d.astype(np.float32)); ok = (d > 1) & (d < 77); depth = np.where(ok, F * B / np.maximum(d, 1e-3), DMAX)
        t = np.clip((np.log(depth) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1); im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
        cv2.imwrite(f"{out}/{i:06d}_{name}.jpg", banner(im, f"{label} (grey = no distance)"), [cv2.IMWRITE_JPEG_QUALITY, 88])
        stats[(name, i)] = (100 * ok.mean(), 100 * ((F * B / np.maximum(d, 1e-3) < 2) & ok).mean())
html = open(out + "/index.html").read(); html = re.sub(r"<!--NEWMODELS-->.*<!--/NEWMODELS-->", "", html, flags=re.S)
sec = ["<!--NEWMODELS--><h2 style='margin:24px 14px 4px'>Newer stereo networks (CPU only, not on the Hailo)</h2>",
       "<p style='margin:4px 14px;max-width:980px;color:#9da7b3'>Same frames and same colours as above (red = near, blue = far, grey = no distance, 0.4 to 10 m). Left to right: left picture, vest stereo (raw), RAFT-Stereo on the PC, then the new networks. They ran on the 20-core PC with their official published weights, unchanged; none was trained on these cameras. There is no ground truth. Percentages under each row are the share of the picture that has a distance, and the share that reads nearer than 2 m.</p>"]
for i in ids:
    cells = [f"{i:06d}_left.jpg", f"{i:06d}_raw.jpg"] + ([] if page else [f"{i:06d}_pc.jpg"]) + []; cells = cells + [f"{i:06d}_{n}.jpg" for n, _, _ in models]
    cells = [c for c in cells if os.path.exists(f"{out}/{c}")]
    sec.append("<div class=g>" + "".join(f"<a href={c} target=_blank><img loading=lazy src={c}></a>" for c in cells) + "</div>")
    sec.append("<div style='margin:0 14px 10px;color:#9da7b3;font-size:13px'>" + ("frame %d: " % i if not page else (__import__("json").load(open(labels))[str(i)] + ": " if labels else "walk %d, frame %d: " % (i // 10000 - 90, i % 10000))) + "; ".join("%s: %.0f%% has a distance, %.0f%% nearer than 2 m" % (l, *stats[(n, i)]) for n, l, _ in models) + "</div>")
if page:
    style = re.search(r"<style>.*?</style>", html, re.S).group(0)
    open(f"{out}/{page}", "w").write("<!DOCTYPE html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>" + title + "</title>" + style + "<body><p style='margin:6px 14px'><a href=index.html style='color:#58a6ff'>&larr; back to the comparison page</a></p>" + "".join(sec).replace("<!--NEWMODELS-->", "").replace("<!--/NEWMODELS-->", "").replace("Newer stereo networks (CPU only, not on the Hailo)", title).replace("then the new networks", "then the new networks") + "</body>"); print("page", page, len(ids), "frames"); sys.exit()
sec.append("<!--/NEWMODELS-->"); html = html.replace("</body>", "".join(sec) + "</body>") if "</body>" in html else html + "".join(sec)
open(out + "/index.html", "w").write(html); print("frames", len(ids), "models", [m[0] for m in models])
