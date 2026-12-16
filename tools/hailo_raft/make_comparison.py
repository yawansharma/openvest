"""Pictures to judge RAFT-on-Hailo by eye: for each frame the rectified left image, depth from float RAFT (20-core machine / PyTorch), depth from RAFT on the Hailo-8, and the difference.
usage (20-core machine, rvenv): make_comparison.py <pi_disparity.npz> <walk_dir> <out_dir>      -> out_dir/index.html + jpgs   (served by the vest at /comparison)"""
import os, sys, json, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"
sys.path.insert(0, HERE); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core"); sys.path.insert(0, OV)
from argparse import Namespace
from raft_stereo import RAFTStereo
from nav.depth import StereoDepth
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
D = np.load(sys.argv[1]); wd = sys.argv[2].rstrip("/"); out = sys.argv[3]; os.makedirs(out, exist_ok=True); walk = os.path.basename(wd)
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); F, B = 537.0, 0.06; h = sd.y1 - sd.y0; PT = (448 - h) // 2
TREE = {307, 312, 367, 371, 437}; DMIN, DMAX = 0.4, 10.0       # colour scale in metres (log); the vest only trusts disparity 1..77 px = 0.42 m .. 32 m
def colour(disp, label):
    ok = (disp > 1) & (disp < 77); dep = np.where(ok, F * B / np.maximum(disp, 1e-3), np.nan)
    t = np.clip((np.log(np.nan_to_num(dep, nan=DMAX)) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1)       # 0 = near, 1 = far
    img = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); img[~ok] = (40, 40, 40); return banner(img, label), ok
def banner(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1); cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); return img
rows = []
for i, dh in zip(D["ids"], D["disp"]):
    i = int(i); l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im[sd.y0:sd.y1], cv2.COLOR_BGR2RGB), PT, 448 - h - PT, 8, 8, cv2.BORDER_REPLICATE)
    t = lambda im: torch.from_numpy(pad(im)).permute(2, 0, 1).float()[None]
    with torch.no_grad(): _, fu = net(t(l), t(r), iters=7, test_mode=True)
    pc = (-fu.numpy().reshape(448, 672))[PT:PT + h, 8:664]; hl = dh[PT:PT + h, 8:664]
    cpc, okp = colour(pc, "RAFT on the 20-core PC (float)"); chl, okh = colour(hl, "RAFT on the Hailo-8 (int8/16-bit)")
    ok = okp & okh; e = np.abs(hl - pc); en = np.clip(e / 4.0, 0, 1); dimg = cv2.applyColorMap((255 * en).astype(np.uint8), cv2.COLORMAP_INFERNO); dimg[~(okp | okh)] = (40, 40, 40)
    left = banner(l[sd.y0:sd.y1], f"original left (rectified) - frame {i}")
    for name, im in (("left", left), ("pc", cpc), ("hailo", chl), ("diff", banner(dimg, "difference |Hailo - PC| (black..yellow = 0..4+ px)"))): cv2.imwrite(f"{out}/{i:06d}_{name}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    ev = e[ok]; rows.append(dict(i=i, tree=i in TREE, med=float(np.median(ev)), p90=float(np.percentile(ev, 90)), gt2=float(100 * (ev > 2).mean()), valid_pc=float(100 * okp.mean()), valid_hl=float(100 * okh.mean())))
    print(rows[-1], flush=True)
bar = np.zeros((40, 656, 3), np.uint8); xs = np.linspace(0, 1, 656); bar[:] = cv2.applyColorMap((255 * (1 - xs)).astype(np.uint8)[None, :], cv2.COLORMAP_TURBO)
for m in (0.5, 1, 2, 4, 8):
    x = int(656 * (np.log(m) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN))); cv2.line(bar, (x, 0), (x, 8), (0, 0, 0), 2); cv2.putText(bar, f"{m} m", (max(0, x - 14), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite(f"{out}/legend.jpg", bar)
html = """<!doctype html><meta charset=utf-8><base href="/comparison/"><meta name=viewport content="width=device-width,initial-scale=1"><title>RAFT: Hailo-8 vs 20-core PC</title>
<style>body{font:15px system-ui,sans-serif;background:#111;color:#ddd;margin:0;padding:16px;max-width:1500px;margin:auto}h1{font-size:20px}.note{background:#222;border-left:4px solid #e90;padding:8px 12px;margin:10px 0;line-height:1.45}
.f{margin:26px 0;border-top:1px solid #444;padding-top:10px}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:6px}.g img{width:100%;display:block;cursor:zoom-in}.tag{display:inline-block;padding:1px 8px;border-radius:9px;background:#555;margin-left:8px;font-size:13px}.tree{background:#2a6}
</style><h1>RAFT-Stereo: on the Hailo-8 vs on the 20-core PC</h1>
<div class=note><b>How to read this.</b> Same stereo pair (the vest's rectified left/right rows), same colour scale. Left to right: the picture, depth from the original float RAFT run on the PC, depth from RAFT compiled for the Hailo-8, and where they differ.
Colours are distance: red = near, blue = far, grey = no reliable value (the vest ignores disparity under 1 px or over 77 px). Click an image to open it full size.</div>
<div class=note><b>Caveats.</b> There is no ground-truth distance for these frames, so this shows how much the Hailo version <i>differs from the PC version</i>, not which one is right. All frames come from one walk (@@WALK@@); frames tagged "you marked this one: should be silent" are the ones you judged by eye earlier as having nothing close (far trees/foliage), where stereo methods tend to read things as near. The Hailo run used 7 iterations, as the PC.</div>
<img src=legend.jpg style="max-width:656px;width:100%"><div style="font-size:13px">distance scale (log)</div>""".replace("@@WALK@@", walk)
for r in rows:
    html += f"""<div class=f><b>frame {r['i']}</b>{'<span class="tag tree">you marked this one: should be silent</span>' if r['tree'] else ''}<span class=tag>median difference {r['med']:.2f} px</span><span class=tag>90% of pixels within {r['p90']:.1f} px</span><span class=tag>{r['gt2']:.0f}% of pixels differ by more than 2 px</span>
<div class=g>""" + "".join(f"<a href={r['i']:06d}_{n}.jpg target=_blank><img loading=lazy src={r['i']:06d}_{n}.jpg></a>" for n in ("left", "pc", "hailo", "diff")) + "</div></div>"
open(f"{out}/index.html", "w").write(html); json.dump(rows, open(f"{out}/stats.json", "w")); print("wrote", out)
