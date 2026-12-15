"""Why does the automatic reference reject (or accept) a frame?  usage: ref_diag.py walk frame  -> pixel counts after each stage"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tools.build_review as B
from nav.depth import StereoDepth
from nav.hazards import Geometry, obstacle_ok, analyse_cues
W = B.W; name, i = sys.argv[1], int(sys.argv[2])
full = [x for x in os.listdir(W) if x.endswith(name)][0]; ids = [json.loads(l)["i"] for l in open(W + full + "/decisions.jsonl")]; k = ids.index(i)
snd = json.load(open(B.OUT + full + "/sound.json")); lv = snd[k][4] or (1.3, 0.0)
sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd); geo.set(*lv); sd.tf.reset(); z = []
for j in range(max(0, k - 9), k + 1): z.append(sd.compute(cv2.imread(f"{W}{full}/left/{ids[j]:06d}.jpg"), cv2.imread(f"{W}{full}/right/{ids[j]:06d}.jpg"))[0])
med = np.nanmedian(np.stack(z[-5:]), axis=0); F, X, H = geo.project(med); r = np.hypot(F, X)
print("level (height m, pitch deg):", lv, " valid depth %.2f" % np.isfinite(med).mean())
a = obstacle_ok(F, X, H); print("obstacle_ok px:", int(a.sum()))
b = a & (r < 1.0); print(" ... & r<1.0:", int(b.sum())); c = b & (np.abs(X) <= 1.0); print(" ... & |X|<=1:", int(c.sum())); d = c & (r > B.P["r_min"]); print(" ... & r>r_min:", int(d.sum()))
o = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, B.K9); print(" ... after 9x9 opening:", int(o.sum()))
s = B.size_ok(o.astype(bool), np.where(np.isfinite(r), r, 9.0)); print(" ... after real-size rule:", int(s.sum()))
n, lab, st, _ = cv2.connectedComponentsWithStats(o, 8)
for q in range(1, n):
    x, y, w, h, ar = st[q]; dd = float(np.median(r[lab == q])); print(f"   comp area {ar} bbox {w}x{h} fill {ar/(w*h):.2f} dist {dd:.2f} -> {w*dd/B.FOCAL:.2f} m wide, {h*dd/B.FOCAL:.2f} m tall")
dbg = []; cues = analyse_cues(z[-1], geo, None, dbg); print("live cues here:", [(c["zone"], round(c["dist"], 2), round(c["az"])) for c in cues])

sm = B.sound_mask(z[-1].astype(np.float32), geo, [{"dist": snd[k][2]}] if snd[k][2] else None)
print("recorded sound at this frame:", snd[k][1:4], "mount", snd[k][4], "| sound mask small px:", None if sm is None else int(sm.sum()))
