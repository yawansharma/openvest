"""Sharpness of every recorded frame (variance of the Laplacian of the left image, and its ratio to the median of the neighbouring frames).
usage: blurstats.py out.json walk [walk ...]"""
import os, sys, json, cv2, numpy as np
cv2.setNumThreads(1)
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
res = {}
for w in sys.argv[2:]:
    ids = [json.loads(l)["i"] for l in open(W + w + "/decisions.jsonl")]; s = []
    for i in ids:
        g = cv2.cvtColor(cv2.imread(f"{W}{w}/left/{i:06d}.jpg"), cv2.COLOR_BGR2GRAY); g = cv2.resize(g, (656, 492)) if g.shape[1] != 656 else g
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        s.append((float(cv2.Laplacian(g, cv2.CV_32F).var()), float(np.abs(gx).mean()), float(np.abs(gy).mean()), float(g.mean())))
    res[w] = {"ids": ids, "lap": [x[0] for x in s], "gx": [x[1] for x in s], "gy": [x[2] for x in s], "mean": [x[3] for x in s]}
json.dump(res, open(sys.argv[1], "w"))
