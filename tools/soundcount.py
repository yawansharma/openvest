"""Sound frames / positions of the CURRENT code over recorded walks (no labels needed). usage: soundcount.py walk [walk ...]; honours analysis_window.json"""
import sys, os, json, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools.replay import load, rerun
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
tot = collections.Counter(); frames = 0; BL = [0, 0]
for w in sys.argv[1:]:
    d = W + w; meta, recs, _ = load(d); lim = json.load(open(d + "/analysis_window.json"))["last_frame"] if os.path.exists(d + "/analysis_window.json") else 10 ** 9
    out = [o for o in rerun(d, recs, meta) if o["i"] <= lim]; pos = collections.Counter(o["audio"][0]["az"] for o in out if o["audio"])
    n = sum(1 for o in out if o["audio"]); nb = sum(1 for o in out if o.get("motion_blur") and o["audio"]); nbf = sum(1 for o in out if o.get("motion_blur")); BL[0] += nb; BL[1] += nbf; frames += len(out); tot.update(pos)
    print(f"{w[9:]:30s} {meta.get('scenario','?'):16s} frames {len(out):4d} sound {n:4d} ({100*n/max(1,len(out)):2.0f}%)  L {pos[-90]:3d} C {pos[0]:3d} R {pos[90]:3d}", flush=True)
print("SMEARED frames", BL[1], "of which with sound", BL[0]); print("TOTAL frames", frames, "positions", dict(tot))
