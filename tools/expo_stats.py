"""Compare recorded walks by exposure and by how much of the walk the blur gate threw away.  usage: expo_stats.py walk_dir [walk_dir ...]
Per walk: exposure cap state, median/90th-percentile shutter time (ms), median gain, share of frames the current BlurGate calls blurred, and the median
sharpness number (Laplacian variance).  Walks recorded before the exposure log existed show '-' for the exposure columns.
These are counts about how the pictures look, not accuracy: there is no ground truth for the new walks."""
import os, sys, json, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); cv2.setNumThreads(1)
from nav.quality import BlurGate
print(f"{'walk':44s} {'cap':>6s} {'frames':>6s} {'shutter ms med/p90':>19s} {'gain med':>8s} {'blurred':>8s} {'sharpness med':>13s}")
for wd in sys.argv[1:]:
    wd = wd.rstrip("/"); n = len(os.listdir(wd + "/left")); bg = BlurGate(); fl = []; sh = []
    for i in range(1, n + 1):
        g = cv2.cvtColor(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.COLOR_BGR2GRAY); b, v = bg.update(g); fl.append(bool(b)); sh.append(v)
    ex = []; gn = []; caps = set()
    try:
        for l in open(wd + "/decisions.jsonl"):
            d = json.loads(l)
            if d.get("exp_us"): ex += [x / 1000 for x in d["exp_us"] if x]; gn += d.get("gain") or []; caps.add(d.get("expo_cap_ms"))
    except OSError: pass
    cap = "-" if not caps else ("off" if caps == {0.0} else "/".join(f"{c:g}" for c in sorted(caps)))
    e = f"{np.median(ex):6.1f} / {np.percentile(ex, 90):5.1f}" if ex else "-"
    print(f"{os.path.basename(wd):44s} {cap:>6s} {n:6d} {e:>19s} {np.median(gn) if gn else float('nan'):8.1f} {100 * np.mean(fl):7.1f}% {np.median(sh):13.1f}")
