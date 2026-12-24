#!/usr/bin/env python3
"""How do Depth Pro 2 S metres (the fixed-size ONNX, float, on the CPU) compare with RAFT-Stereo's on recorded walks?
No ground truth: this is agreement between two estimates, not accuracy.  usage: dp2env/bin/python -I check_dp2s.py [WxH]"""
import os, sys, glob, json, numpy as np, cv2, onnxruntime
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from nav.depth import StereoDepth
size = tuple(int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "384x288").split("x"))
sd = StereoDepth(rows=(0.12, 1.0)); W, H = sd.size
opt = onnxruntime.SessionOptions(); opt.intra_op_num_threads = 2
net = onnxruntime.InferenceSession(f"{ROOT}/models/depthpro2/depthpro2s_{size[0]}x{size[1]}.onnx", opt, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
uu = np.broadcast_to(np.arange(W), (H, W)); rows = np.zeros((H, W), bool); rows[sd.y0:sd.y1] = True


def colour(depth):
    ok = np.isfinite(depth) & (depth > 0); v = ((np.log(10) - np.log(np.clip(np.where(ok, depth, 10), 0.4, 10))) / (np.log(10) - np.log(0.4)) * 255).astype(np.uint8)
    im = cv2.applyColorMap(v, cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im


res = []; strip = []
for f in sorted(glob.glob(ROOT + "/captures/stairs_depth/20261220_*_hailo.npz")):
    w = os.path.basename(f)[:-len("_hailo.npz")]; z = np.load(f); ids = z["ids"]; disp = z["disp"]
    for n in np.linspace(0, len(ids) - 1, 4).astype(int):
        i = int(ids[n]); d = f"{ROOT}/captures/walks/{w}"
        L = cv2.imread(f"{d}/left/{i:06d}.jpg"); R = cv2.imread(f"{d}/right/{i:06d}.jpg")
        L = cv2.resize(L, sd.size) if L.shape[1] != W else L; R = cv2.resize(R, sd.size) if R.shape[1] != W else R
        l, _ = sd.rectify(L, R)
        x = cv2.cvtColor(cv2.resize(l, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        inv = net.run(None, {"image": ((x - MEAN) / STD).transpose(2, 0, 1)[None]})[0][0, 0]
        dp = cv2.resize((sd.f / W) / np.maximum(inv, 1e-4), (W, H), interpolation=cv2.INTER_LINEAR)      # metres
        ds = disp[n].astype(np.float32); ok = np.isfinite(ds) & (ds > 3) & (ds < sd.max_disp - 3) & rows & (uu >= ds + 4)
        raft = np.full((H, W), np.nan, np.float32); raft[ok] = sd.f * sd.B / ds[ok]
        near = ok & (raft > 0.4) & (raft < 3.0)
        if near.sum() < 2000: continue
        q = dp[near] / raft[near]; med = float(np.median(q))
        res.append(dict(walk=w[9:], i=i, ratio=med, spread=float(np.median(np.abs(q / med - 1)))))
        if n == np.linspace(0, len(ids) - 1, 4).astype(int)[1] and len(strip) < 6:
            row = np.hstack([cv2.resize(a, (400, 300)) for a in (l, colour(dp), colour(raft))])
            cv2.putText(row, f"{w[9:]} #{i}  DepthPro2-S / RAFT = {med:.2f}", (6, 20), 0, 0.55, (255, 255, 255), 2); strip.append(row)
r = np.array([x["ratio"] for x in res])
print(f"{size[0]}x{size[1]}: {len(res)} frames; DepthPro2-S depth / RAFT depth (0.4-3 m pixels), per-frame median:")
print(f"   overall median {np.median(r):.2f}   middle 80% of frames {np.percentile(r, 10):.2f} .. {np.percentile(r, 90):.2f}   min {r.min():.2f}  max {r.max():.2f}")
print(f"   within a frame, typical disagreement after removing that factor: {np.median([x['spread'] for x in res]) * 100:.0f}%")
cv2.imwrite(f"{ROOT}/captures/comparison/depthpro2s_check.jpg", np.vstack(strip)); json.dump(res, open(f"{ROOT}/captures/comparison/depthpro2s_check.json", "w"))
