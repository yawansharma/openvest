"""why is one frame TP/FP in the probe?  usage: ref_dbg.py walk frame"""
import sys, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
import tools.ref_probe as RP, tools.build_review as B
name, i = sys.argv[1], int(sys.argv[2]); B.P.update(dict(RP.DEFAULT)); B.P.update(r_min=0.41, big_px=500)
full, ids, lv = RP.data[name] if name in RP.data else (None, None, None)
k = ids.index(i); snd = RP.json.load(open(B.OUT + full + "/sound.json")); z, lo = RP.window_depth(full, ids, k); mounts = [snd[j][4] for j in range(lo, lo + len(z))]
ref, small = B.auto_reference(z, RP.geo, mounts); kk = k - lo
print("ref per window frame:", {lo + j: bool(ref[j]) for j in range(len(z))}); RP.geo.set(*(mounts[kk] or (1.3, 0.0)))
sm = B.sound_mask(z[kk].astype(np.float32), RP.geo, [{"dist": snd[k][2]}]); print("sound mask px", None if sm is None else int(sm.sum()), "solid", getattr(B.sound_mask, "solid", None))
for j in range(max(0, kk - 3), min(len(z), kk + 4)):
    print(j + lo, "ref px", None if small.get(j) is None else int(small[j].sum()), "overlap", None if sm is None or small.get(j) is None else int((sm & small[j]).sum()))
