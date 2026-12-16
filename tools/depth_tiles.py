"""Small colour pictures of each method's depth map for every frame listed on /review.   usage: depth_tiles.py <method>[ <method>...]   (sgbm raft banet_sf banet_kitti hitnet)
Reads <walk>/depth_cache_<tag>.npz, writes depth_tiles/<walk>/<method>_<frame>.jpg (328x246).  Colours as on the dashboard: warm = near, cold = far, dark grey = no value.  Scale 0.4 m (red) .. 5 m (blue)."""
import os, sys, json, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, ".."))
import build_review as B
W = os.path.join(H, "..", "captures", "walks"); OUT = os.path.join(H, "..", "depth_tiles"); F = json.load(open(os.path.join(H, "review_frames.json")))
for m in sys.argv[1:]:
    done = 0
    for w, frames in F.items():
        tag = B.tag_for(w) if m == "sgbm" else m; p = os.path.join(W, w, "depth_cache_%s.npz" % tag)
        if not os.path.exists(p): continue
        ids = [json.loads(l)["i"] for l in open(os.path.join(W, w, "decisions.jsonl")) if '"mark"' not in l]; ix = {i: n for n, i in enumerate(ids)}
        D = np.load(p)["depth"]; os.makedirs(os.path.join(OUT, w), exist_ok=True)
        for i in frames:
            if i not in ix or ix[i] >= len(D): continue
            d = D[ix[i]].astype(np.float32); ok = np.isfinite(d) & (d > 0); v8 = ((5.0 - np.where(ok, np.minimum(d, 5.0), 5.0)) * (255 / 4.6)).clip(0, 255).astype(np.uint8)
            im = cv2.applyColorMap(v8, cv2.COLORMAP_TURBO); im[~ok] = (24, 24, 24); im = cv2.resize(im, (328, 246), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(OUT, w, "%s_%d.jpg" % (m, i)), im, [cv2.IMWRITE_JPEG_QUALITY, 70]); done += 1
    print(m, done, "tiles")
