#!/usr/bin/env python3
"""Reference labels for a walk, inferred (not typed in): which frames have a REAL obstacle in the 1 m corridor?
   python3 -I tools/autolabel.py captures/walks/<folder>
Uses what the live system cannot: frames from the future.  Per frame: 5-frame median of the depth (kills flicker), keep 0.45-1.0 m
(0.40 m is the search limit = phantom), inside the +-corridor, opening 9x9, then a SOLID mass (>= 1200 px and >= 40 px tall AND wide)
must remain.  Frames are labelled obstacle if such a mass exists; runs shorter than 4 frames are dropped, gaps <= 3 frames bridged.
Writes <walk>/annotations.json (segments clear_walk / obstacle_ahead + the per-frame reference) for tools/replay.py.
The labels are only as good as stereo depth, so they must be eyeballed against review/sheet_*.jpg (done for the first 8 walks)."""
import os, sys, json
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools.replay import load, rerun
from nav.hazards import WEDGE

d = sys.argv[1]; meta, recs, _ = load(d)
buf, ref = [], {}
def hook(r, lf, rect, depth, zones, geo):
    buf.append((r["i"], depth.copy()))
rerun(d, recs, meta, hook)
W = 656; f = 537.0; hw = WEDGE["half_width_m"]; K = np.ones((9, 9), np.uint8)
for k, (i, _) in enumerate(buf):
    st = np.stack([b[1] for b in buf[max(0, k - 2):k + 3]]); med = np.nanmedian(st, axis=0)
    ys, xs = np.mgrid[0:med.shape[0], 0:med.shape[1]]
    X = (xs - W / 2) / f * med
    m = np.isfinite(med) & (med > 0.45) & (med < WEDGE["range_m"]) & (np.abs(X) <= hw)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, K)
    n, lab, stt, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for c in range(1, n):
        x, y, w, h, a = stt[c]
        if a >= 1200 and w >= 40 and h >= 40: best = c if best is None or a > stt[best][4] else best
    ref[i] = round(float(np.median(med[lab == best])), 2) if best else None
ids = [i for i, _ in buf]; on = [ref[i] is not None for i in ids]
for k in range(len(on)):                                  # bridge short gaps, drop short runs
    if not on[k] and any(on[max(0, k - 3):k]) and any(on[k + 1:k + 4]): on[k] = True
segs, k = [], 0
while k < len(on):
    j = k
    while j < len(on) and on[j] == on[k]: j += 1
    if on[k] and j - k < 4: on[k:j] = [False] * (j - k)
    k = j
k = 0
while k < len(on):
    j = k
    while j < len(on) and on[j] == on[k]: j += 1
    segs.append({"label": "obstacle_ahead" if on[k] else "clear_walk", "f0": ids[k], "f1": ids[j - 1]}); k = j
json.dump({"segments": segs, "reference_m": {str(i): ref[i] for i in ids}, "method": "autolabel v1"}, open(os.path.join(d, "annotations.json"), "w"))
print(os.path.basename(d.rstrip("/")), meta["scenario"], [(s["label"][:3], s["f0"], s["f1"]) for s in segs])
