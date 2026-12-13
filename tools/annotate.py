#!/usr/bin/env python3
"""Make review sheets of a recorded walk so it can be annotated by LOOKING at it (no live taps needed).
   python3 -I tools/annotate.py captures/walks/<folder>  [--step 5]
Writes <walk>/review/sheet_XX.jpg : 3x3 tiles, one every --step frames (~1 s), each tile = left image + depth tint
(red = counted obstacle region) + frame/time, live decision, nearest distance straight ahead and the walker's
sideways image motion (yaw) / speed cue.  Also review/motion.json (per frame: yaw px, ahead distance).
Annotations are then written as <walk>/annotations.json: {"segments":[{"label":..., "f0":..., "f1":...}]}
labels: clear_walk | obstacle_ahead | obstacle_left | obstacle_right | passing_beside"""
import os, sys, json, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools.replay import load, rerun

ap = argparse.ArgumentParser(); ap.add_argument("walk"); ap.add_argument("--step", type=int, default=5); a = ap.parse_args()
d = a.walk; meta, recs, _ = load(d); out = os.path.join(d, "review"); os.makedirs(out, exist_ok=True)
tiles, motion, prev = [], {}, None
t0 = recs[0]["ts"]
live = {r["i"]: r for r in recs}

def hook(r, lf, rect, depth, zones, geo):
    global prev
    g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32); sh = 0.0
    if prev is not None:
        (dx, dy), resp = cv2.phaseCorrelate(prev, g); sh = float(dx)
    prev = g
    motion[r["i"]] = {"yaw_px": round(sh, 1), "ahead_m": None if (zones["ahead"] is None or zones["ahead"] != zones["ahead"]) else round(float(zones["ahead"]), 2)}
    if (r["i"] - recs[0]["i"]) % a.step: return
    img = rect.copy(); H = img.shape[0]
    dd = np.full(img.shape[:2], np.nan, np.float32); dd[-depth.shape[0]:] = depth if depth.shape[0] <= H else depth[:H]
    valid = np.isfinite(dd); col = cv2.applyColorMap(np.clip(255 - dd / 4 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[valid] = (0.55 * img[valid] + 0.45 * col[valid]).astype(np.uint8)
    L = live[r["i"]]
    cv2.rectangle(img, (0, 0), (img.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(img, f"f{r['i']} t={r['ts']-t0:.1f}s ahead={motion[r['i']]['ahead_m']} yaw={sh:+.1f}px", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "LIVE: " + L["headline"], (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255) if L["audio"] or L["speech"] else (120, 255, 120), 1)
    tiles.append(cv2.resize(img, (480, 360)))

rerun(d, recs, meta, hook)
for k in range(0, len(tiles), 9):
    ch = tiles[k:k + 9]; ch += [np.zeros_like(tiles[0])] * (9 - len(ch))
    cv2.imwrite(os.path.join(out, f"sheet_{k//9:02d}.jpg"), np.vstack([np.hstack(ch[j:j + 3]) for j in (0, 3, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
json.dump(motion, open(os.path.join(out, "motion.json"), "w"))
print(f"{len(tiles)} tiles -> {(len(tiles)+8)//9} sheets in {out}")
