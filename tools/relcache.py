"""Run the NPU relative-depth net (Depth Anything V2 small) on every saved frame of a walk -> rel_cache.npz (float16 224x224, higher = nearer).
Needs the Hailo device free (stop the nav service first). Usage: python3 -I tools/relcache.py captures/walks/<walk> [...]"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.reldepth import RelDepth
from nav.depth import StereoDepth

def main(dirs):
    rd = RelDepth(); sd = StereoDepth(rows=(0.12, 1.0))
    for d in dirs:
        out = os.path.join(d, "rel_cache.npz")
        recs = [json.loads(l) for l in open(os.path.join(d, "decisions.jsonl"))]
        arr = []
        for r in recs:
            lf = cv2.imread(os.path.join(d, "left", f"{r['i']:06d}.jpg")); rf = cv2.imread(os.path.join(d, "right", f"{r['i']:06d}.jpg"))
            l, _ = sd.rectify(lf, rf); arr.append(rd.infer(l).astype(np.float16))
        np.savez(out + ".tmp.npz", rel=np.stack(arr)); os.replace(out + ".tmp.npz", out); print(d, len(arr), flush=True)

if __name__ == "__main__": main(sys.argv[1:])
