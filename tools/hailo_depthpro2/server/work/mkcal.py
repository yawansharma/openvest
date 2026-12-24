"""calib_256x192.npz -> calib_dark.npz: pictures 7, 15, 23 ... (32 of 256) are darkened as in qat.py darken(); the 8 that sweep.py scores (5::32) stay as they are"""
import numpy as np
z = np.load("calib_256x192.npz"); im = z["images"].copy(); g = np.random.default_rng(7); before = im.copy()
for i in range(7, 256, 8):
    u = im[i].astype(np.float64) / 255; v = np.clip(u, 1e-4, 1) ** (1 + 1.5 * g.random()); goal = 4 * 10 ** g.random() / 255
    v = v * min(1, goal / v.mean()) + (0.3 + 1.7 * g.random()) / 255 * g.standard_normal(v.shape); im[i] = np.clip(v * 255, 0, 255).round().astype(np.uint8)
l = im.mean((1, 2, 3)); print("changed", int((im != before).any((1, 2, 3)).sum()), "scored ones untouched", bool((im[5::32] == before[5::32]).all()), "darkened, brightness", np.sort(l[7::8]).round(0)); np.savez("calib_dark.npz", images=im)
