"""Run the vest's current BlurGate over recorded walks and report the blur episodes.  usage: blur_runs.py out.json walk_dir [walk_dir ...]
Per walk: frame count, blurred frames, lengths of blurred runs, and the 120-frame window with the most blurred frames (start = file number)."""
import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); cv2.setNumThreads(1)
from nav.quality import BlurGate
res = {}
for wd in sys.argv[2:]:
    wd = wd.rstrip("/"); n = len(os.listdir(wd + "/left")); bg = BlurGate(); fl = []; sh = []
    for i in range(1, n + 1):
        g = cv2.cvtColor(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.COLOR_BGR2GRAY); b, v = bg.update(g); fl.append(bool(b)); sh.append(v)
    runs = []; c = 0
    for b in fl + [False]:
        if b: c += 1
        elif c: runs.append(c); c = 0
    W = 120; best = max(range(0, max(1, n - W + 1)), key=lambda s: sum(fl[s:s + W])) if n > W else 0
    res[os.path.basename(wd)] = dict(frames=n, blurred=int(sum(fl)), runs=runs, best_start=best + 1, best_count=int(sum(fl[best:best + W])), flags=fl, sharp=[round(x, 1) for x in sh])
    print(os.path.basename(wd), n, "blurred", sum(fl), "runs", len(runs), "run lengths 1/2/3+", runs.count(1), runs.count(2), sum(1 for r in runs if r >= 3), "best window start", best + 1, "count", sum(fl[best:best + W]), flush=True)
json.dump(res, open(sys.argv[1], "w"))
