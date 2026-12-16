"""/comparison: adds 'raw stereo, shift fixed + smoothing' to every frame, and an extra section with frames where the fix pushed things NEARER (the risky ones).
usage (wls_venv): add_fixed_wls.py <walk_dir> <comparison_dir>"""
import sys, os, re, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, os.path.join(HERE, ".."))
from nav.depth import StereoDepth; from stereo_fix import sgbm_fixed, sgbm_fixed_wls
wd, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"); DMIN, DMAX, B = 0.4, 10.0, 0.06
rows = json.load(open(out + "/stats.json")); html = open(out + "/index.html").read(); g = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0))
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
def paint(d, text, name):
    ok = np.isfinite(d) & (d > 1) & (d < 77); depth = np.where(ok, sd.f * B / np.maximum(d, 1e-3), np.nan)
    t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40)
    cv2.imwrite(f"{out}/{name}", banner(im, text), [cv2.IMWRITE_JPEG_QUALITY, 88]); return float(100 * ok.mean()), float(100 * (ok & (d > 16.1)).sum() / max(ok.sum(), 1))
def run(i):
    rl, rr = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); rl, rr = rl[sd.y0:sd.y1], rr[sd.y0:sd.y1]
    d, s = sgbm_fixed_wls(g(rl), g(rr), rl); v, n = paint(d, f"raw stereo, shift fixed + smoothing ({-s:.1f} px removed)", f"{i:06d}_fixedwls.jpg")
    return rl, rr, s, v, n
for r in rows:
    i = r["i"]; _, _, s, r["valid_fixedwls"], r["near_fixedwls"] = run(i)
    if f"{i:06d}_fixedwls.jpg" not in html: html = re.sub(rf"(<a href={i:06d}_raw\.jpg)", rf"<a href={i:06d}_fixedwls.jpg target=_blank><img loading=lazy src={i:06d}_fixedwls.jpg></a>\1", html, count=1)
    print(i, f"shift {s:+.1f} valid {r['valid_fixedwls']:.0f}% near {r['near_fixedwls']:.0f}%", flush=True)
# intro sentence: rebuilt cleanly (earlier edits had piled up duplicates)
a = html.find("<b>raw stereo with the sideways"); b = html.find("depth from the original float RAFT run on the PC")
intro = ("<b>raw stereo with the sideways shift fixed</b> (the matcher also searches for far things that sit 'behind infinity' because the left/right pictures are shifted sideways, then removes that shift), "
         "<b>the same + smoothing</b> (edge-aware filter on top; filled-in areas are guesses, not measurements), "
         "<b>raw stereo (what the vest actually uses, no RAFT)</b>, "
         "<b>raw stereo full-size + smoothing</b> (plain matcher at full size, then the same filter; no shift fix), ")
if a > 0 and b > a: html = html[:a] + intro + html[b:]
# extra section: frames where the fix made things nearer
extra = [265, 185, 233, 449]; sec = "<h2 style='margin:24px 10px 4px'>Frames where the fix pushed things NEARER (the risky cases: is it right or wrong?)</h2>"
for i in extra:
    if not os.path.exists(f"{wd}/left/{i:06d}.jpg"): continue
    rl, rr, s, v, n = run(i); cv2.imwrite(f"{out}/{i:06d}_left.jpg", banner(rl, f"original left (rectified) - frame {i}"), [cv2.IMWRITE_JPEG_QUALITY, 88])
    d0 = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); p, _ = d0.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); dep, _ = d0.compute(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    dd = np.where(np.isfinite(dep), d0.f * d0.B / dep, np.nan); paint(np.pad(dd[d0.y0:d0.y1], ((0, 0), (0, 0))), "raw stereo (vest, as is)", f"{i:06d}_raw.jpg")
    d, s2 = sgbm_fixed(g(rl), g(rr)); paint(d, f"raw stereo, shift fixed ({-s2:.1f} px removed)", f"{i:06d}_fixed.jpg"); _ = [None]
    sec += (f"<div style='margin:6px 10px'><b>frame {i}</b>: " + " ".join(f"<a href={i:06d}_{k}.jpg target=_blank><img loading=lazy src={i:06d}_{k}.jpg style='width:24%'></a>" for k in ("left", "raw", "fixed", "fixedwls")) + "</div>"); print("extra", i, flush=True)
if "Frames where the fix pushed" not in html: html = html.replace("</body>", sec + "</body>") if "</body>" in html else html + sec
open(out + "/index.html", "w").write(html); json.dump(rows, open(out + "/stats.json", "w")); print("done")
