"""Raw stereo (the vest's own StereoDepth code) and RAFT-Stereo (float, PyTorch) on full-sensor 8 MP pairs, at three working sizes, rendered side by side.
usage (20-core machine, rvenv):  run_8mp.py <pairs_dir (with left/ right/)> <out_dir>      -> out_dir/8mp.html + jpgs
The vest calibration was made at 1640x1232 (same field of view as 3280x2464), so for 8 MP it is scaled by 2 exactly as nav/depth.py scales it for 656x492."""
import os, sys, glob, time, json, numpy as np, cv2, torch
OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"
sys.path[:0] = [RAFT + "/src", RAFT + "/src/core", OV]
from argparse import Namespace
from raft_stereo import RAFTStereo
from nav.depth import StereoDepth
torch.set_num_threads(os.cpu_count()); cv2.setNumThreads(os.cpu_count())
pairs_dir, out = sys.argv[1].rstrip("/"), sys.argv[2]; os.makedirs(out, exist_ok=True); B = 0.06; DMIN, DMAX = 0.4, 10.0
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
SIZES = {"656": (656, 492), "1640": (1640, 1232), "3280": (3280, 2464)}      # working sizes; 656x492 is what the vest runs
SD = {}
for k, sz in SIZES.items():
    s = sz[0] / 656.0; os.environ["STEREO_SCALE"] = "0.5"          # the vest's own half-resolution matching trick
    SD[k] = StereoDepth(size=sz, max_disp=int(round(80 * s)), rows=(0.0, 1.0))
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1); cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA); return img
def colour(depth):
    ok = np.isfinite(depth); t = np.clip((np.log(np.where(ok, depth, DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)
    im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im, 100 * ok.mean()
def show(im, w=1312): return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA if im.shape[1] > w else cv2.INTER_NEAREST)
def raft_depth(sd, l, r, iters):
    h, w = l.shape[:2]; ph, pw = (-h) % 32, (-w) % 32; pt, pl = ph // 2, pw // 2
    pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), pt, ph - pt, pl, pw - pl, cv2.BORDER_REPLICATE)
    t = lambda im: torch.from_numpy(pad(im)).permute(2, 0, 1).float()[None]
    with torch.no_grad(): _, fu = net(t(l), t(r), iters=iters, test_mode=True)
    d = (-fu.numpy()[0, 0])[pt:pt + h, pl:pl + w]; s = w / 656.0
    ok = (d > 1.0 * s) & (d < (80 - 3.0) * s); return np.where(ok, sd.f * B / np.maximum(d, 1e-3), np.nan).astype(np.float32)
def epipolar(l, r):
    """vertical offset of matched feature points in the rectified pair (should be ~0 if the calibration holds at this size)"""
    g = lambda x: cv2.cvtColor(cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    o = cv2.ORB_create(4000); a, da = o.detectAndCompute(g(l), None); b, db = o.detectAndCompute(g(r), None)
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db); dy = np.array([2 * (a[x.queryIdx].pt[1] - b[x.trainIdx].pt[1]) for x in m]); dx = np.array([2 * (a[x.queryIdx].pt[0] - b[x.trainIdx].pt[0]) for x in m])
    keep = np.abs(dy) < 40; return float(np.median(np.abs(dy[keep]))), int(keep.sum())
rows = []
for lp in sorted(glob.glob(pairs_dir + "/left/*.jpg")):
    name = os.path.basename(lp)[:-4]; L8 = cv2.imread(lp); R8 = cv2.imread(lp.replace("/left/", "/right/")); row = dict(name=name, panels={}); print("pair", name, flush=True)
    for key, sz in SIZES.items():
        sd = SD[key]; l = cv2.resize(L8, sz, interpolation=cv2.INTER_AREA) if sz[0] != 3280 else L8; r = cv2.resize(R8, sz, interpolation=cv2.INTER_AREA) if sz[0] != 3280 else R8
        t0 = time.time(); depth, rl = sd.compute(l, r); ts = time.time() - t0; im, v = colour(depth); rr = sd.rect_right
        if key == "1640": row["epi_dy_px_at_1640"], row["epi_n"] = epipolar(rl, rr); cv2.imwrite(f"{out}/8mp_{name}_left.jpg", show(banner(rl, f"original left, rectified ({sz[0]}x{sz[1]})")), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(f"{out}/8mp_{name}_sgbm{key}.jpg", show(banner(im, f"raw stereo @ {sz[0]}x{sz[1]}")), [cv2.IMWRITE_JPEG_QUALITY, 88]); row["panels"][f"sgbm{key}"] = dict(valid=v, secs=ts)
        t0 = time.time(); it = 7 if key == "656" else 32; dr = raft_depth(sd, rl, rr, it); tr = time.time() - t0; im2, v2 = colour(dr)
        cv2.imwrite(f"{out}/8mp_{name}_raft{key}.jpg", show(banner(im2, f"RAFT @ {sz[0]}x{sz[1]} ({it} iterations)")), [cv2.IMWRITE_JPEG_QUALITY, 88]); row["panels"][f"raft{key}"] = dict(valid=v2, secs=tr, iters=it)
        print(f"   {key}: stereo {ts:.1f}s valid {v:.0f}% | RAFT {tr:.1f}s valid {v2:.0f}%", flush=True)
    cv2.imwrite(f"{out}/8mp_{name}_orig_right.jpg", show(R8, 820), [cv2.IMWRITE_JPEG_QUALITY, 88]); rows.append(row); json.dump(rows, open(f"{out}/8mp_stats.json", "w"))
html = """<!doctype html><meta charset=utf-8><base href="/comparison/"><meta name=viewport content="width=device-width,initial-scale=1"><title>8 MP: raw stereo vs RAFT</title>
<style>body{font:15px system-ui,sans-serif;background:#111;color:#ddd;margin:0;padding:16px;max-width:1700px;margin:auto}h1{font-size:20px}.note{background:#222;border-left:4px solid #e90;padding:8px 12px;margin:10px 0;line-height:1.45}
.f{margin:30px 0;border-top:1px solid #444;padding-top:10px}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:6px;margin-top:6px}.g img{width:100%;display:block}.tag{display:inline-block;padding:1px 8px;border-radius:9px;background:#555;margin-left:8px;font-size:13px}a{color:#8cf}</style>
<h1>8 MP pictures from the vest cameras: raw stereo vs RAFT</h1><p><a href="/comparison/">&larr; RAFT on Hailo vs PC</a></p>
<div class=note><b>What this is.</b> Full-sensor (3280x2464) pairs from the two cameras, rectified with the vest calibration scaled up (the calibration was made at 1640x1232, same field of view). Each pair is processed at three working sizes: 656x492 (what the vest runs), 1640x1232 and the full 3280x2464.
<b>Raw stereo</b> = the vest's own matcher (nav/depth.py: SGBM with its half-resolution matching, no temporal filter). <b>RAFT</b> = the float RAFT-Stereo-realtime on the 20-core PC (7 iterations at 656x492, 32 at the larger sizes because the disparities are bigger). Nothing here ran on the Hailo.
Colours: red = near, blue = far (log scale 0.4-10 m), grey = no value (the vest ignores anything under about 0.42 m or with no reliable match, scaled to each size).</div>
<div class=note><b>Caveats.</b> No ground truth: these are pictures to judge by eye, not scores. The two cameras are read one after the other (about 12 ms apart), so anything moving in the frame (a person) is slightly different between left and right. The scaled calibration was not re-measured at 8 MP: see the row-alignment number per pair (should be near 0 px; if it is several pixels the 8 MP result is unreliable).</div>"""
for r in rows:
    n = r["name"]; p = r["panels"]
    html += f"<div class=f><b>pair {n}</b><span class=tag>row alignment after rectification: {r['epi_dy_px_at_1640']:.2f} px (median, {r['epi_n']} feature matches, at 1640 wide)</span><div class=g><a href=8mp_{n}_left.jpg target=_blank><img loading=lazy src=8mp_{n}_left.jpg></a><a href=8mp_{n}_orig_right.jpg target=_blank><img loading=lazy src=8mp_{n}_orig_right.jpg></a></div>"
    for kind, title in (("sgbm", "Raw stereo (vest matcher)"), ("raft", "RAFT (float, PC)")):
        html += f"<div style='margin-top:8px'><b>{title}</b>" + "".join(f"<span class=tag>{k}: {p[kind+k]['valid']:.0f}% pixels with a value, {p[kind+k]['secs']:.1f} s</span>" for k in SIZES) + "</div><div class=g>" + "".join(f"<a href=8mp_{n}_{kind}{k}.jpg target=_blank><img loading=lazy src=8mp_{n}_{kind}{k}.jpg></a>" for k in SIZES) + "</div>"
    html += "</div>"
open(f"{out}/8mp.html", "w").write(html); print("wrote", out)
