"""Brightened copy of a recorded walk, for testing whether dim pictures are what hurts the stereo networks.
usage: brighten_walk.py <src_walk_dir> <dst_walk_dir> [target_mean=100] [max_gain=8] [gamma=0.8]
Per stereo pair (so left and right always get the SAME curve and stay photometrically consistent):
  s = clip(target_mean / mean_luma_of_left, 1, max_gain)   linear gain, then   out = 255 * (min(1, in/255 * s)) ** gamma
Writes dst/left/NNNNNN.jpg, dst/right/NNNNNN.jpg (same file numbers) and a copy of meta.json (+ "brightened": {...}), so tools/newmodels/walk_depth.py and walk_video_panels.py accept dst as a walk.
Pixels are only rescaled: detail lost to noise or 8-bit quantisation in the dark cannot come back, it is just made visible to the network."""
import os, sys, json, shutil, numpy as np, cv2
src, dst = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
target = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0; max_gain = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0; gamma = float(sys.argv[5]) if len(sys.argv) > 5 else 0.8
os.makedirs(dst + "/left", exist_ok=True); os.makedirs(dst + "/right", exist_ok=True)
x = np.arange(256, dtype=np.float32) / 255.0; gains = []
for f in sorted(os.listdir(src + "/left")):
    l = cv2.imread(f"{src}/left/{f}"); r = cv2.imread(f"{src}/right/{f}")
    s = float(np.clip(target / max(float(cv2.cvtColor(l, cv2.COLOR_BGR2GRAY).mean()), 1.0), 1.0, max_gain)); gains.append(s)
    lut = (255.0 * np.minimum(1.0, x * s) ** gamma).round().astype(np.uint8)
    cv2.imwrite(f"{dst}/left/{f}", cv2.LUT(l, lut), [cv2.IMWRITE_JPEG_QUALITY, 95]); cv2.imwrite(f"{dst}/right/{f}", cv2.LUT(r, lut), [cv2.IMWRITE_JPEG_QUALITY, 95])
m = json.load(open(src + "/meta.json")); m["brightened"] = {"target_mean": target, "max_gain": max_gain, "gamma": gamma, "source": os.path.basename(src)}
json.dump(m, open(dst + "/meta.json", "w"), indent=1)
print(os.path.basename(src), len(gains), "pairs, gain min/median/max", round(min(gains), 1), round(float(np.median(gains)), 1), round(max(gains), 1))
