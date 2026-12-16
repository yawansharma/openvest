"""Data for the /comparison/fastsam.html page: FastSAM segments of the rectified LEFT picture + one distance per segment for every depth source.
Run on the 20-core machine (needs numpy, cv2).  usage:
  make_fastsam_page.py <walk_dir> <inputs.npz> <out_dir> [name:Label:path.npz[:pad]]...
Built-in sources: vest stereo and RAFT-Stereo on the PC (the walk's depth caches, metres).  Extra sources are disparity files (keys ids, disp; 0/NaN = unknown):
'pad' = the Hailo RAFT layout (448x672 padded, rows y0:y1 centred, columns 8:664).  Output: sam_<id>.png (segment id per pixel, 0 = none), sam_<id>_left.jpg, fastsam_data.json."""
import os, sys, json, numpy as np, cv2
wd, inp, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3].rstrip("/"); os.makedirs(out, exist_ok=True)
I = np.load(inp); ids = [int(i) for i in I["ids"]]; F, B, Y0, Y1 = float(I["f"]), float(I["B"]), int(I["y0"]), int(I["y1"]); H, W = 492, 656
lab = np.load(wd + "/sam_labels.npz")["lab"]; src = {}                       # name -> (label, fn(i) -> depth HxW with NaN)
c1 = np.load(wd + "/depth_cache.npz")["depth"]; c2 = np.load(wd + "/depth_cache_raft.npz")["depth"]
src["vest"] = ("Vest stereo (SGBM, as the vest runs it)", lambda i: c1[i].astype(np.float32)); src["raft_pc"] = ("RAFT-Stereo on the PC", lambda i: c2[i].astype(np.float32))
def disp_src(path, pad):
    D = np.load(path); m = {int(i): d for i, d in zip(D["ids"], D["disp"])}
    def fn(i):
        if i not in m: return None
        d = m[i]
        if pad: h = Y1 - Y0; PT = (448 - h) // 2; full = np.zeros((H, W), np.float32); full[Y0:Y1] = d[PT:PT + h, 8:664]; d = full
        d = np.nan_to_num(d.astype(np.float32)); ok = (d > 1) & (d < 77); return np.where(ok, F * B / np.maximum(d, 1e-3), np.nan).astype(np.float32)
    return fn
for a in sys.argv[4:]:
    p = a.split(":"); src[p[0]] = (p[1], disp_src(p[2], len(p) > 3 and p[3] == "pad"))
u = (np.arange(W, dtype=np.float32) - W / 2)[None, :]; data = {"f": F, "B": B, "W": W, "H": H, "sources": {k: v[0] for k, v in src.items()}, "frames": {}}
rect = I["left"]
for n, i in enumerate(ids):
    L = lab[i]; cv2.imwrite(f"{out}/sam_{i:06d}.png", L); cv2.imwrite(f"{out}/sam_{i:06d}_left.jpg", cv2.cvtColor(rect[n], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    segs = []
    for sid in range(1, int(L.max()) + 1):
        m = L == sid; a = int(m.sum())
        if a < 80: continue
        ys, xs = np.nonzero(m); s = {"id": sid, "area": round(a / (H * W), 4), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "cx": int(xs.mean()), "cy": int(ys.mean()), "d": {}}
        for k, (_, fn) in src.items():
            D = fn(i)
            if D is None: continue
            z = D[m]; z = z[np.isfinite(z) & (z > 0.2)]
            if z.size < 20: s["d"][k] = None; continue
            lat = ((u * np.ones((H, 1), np.float32))[m] * D[m] / F); lat = lat[np.isfinite(lat)]
            s["d"][k] = {"med": round(float(np.median(z)), 2), "p10": round(float(np.percentile(z, 10)), 2), "p90": round(float(np.percentile(z, 90)), 2), "valid": round(float(z.size / a), 2), "x": round(float(np.median(lat)), 2)}
        segs.append(s)
    data["frames"][str(i)] = {"segs": segs, "have": [k for k in src if src[k][1](i) is not None]}
json.dump(data, open(out + "/fastsam_data.json", "w"), separators=(",", ":")); print("frames", len(ids), "sources", list(src), "segments", sum(len(v["segs"]) for v in data["frames"].values()))
