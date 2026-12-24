"""Builds captures/comparison/stairs_videos.html (served at /comparison/stairs_videos.html) from captures/stairs_depth/videos/*_bright.mp4 (four panels), *_vs.mp4 (three) and the depth files.
usage (from the navigation folder): python3 -I tools/newmodels/make_stairs_page.py"""
import os, sys, json, shutil, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from bright_section import depth_html
import today_section as TS
C = "captures/comparison"; V = "captures/stairs_depth/videos"; D = "captures/stairs_depth"; F, B = 537.0, 0.06; items = []
v = lambda d: (d > 1) & (d < 77)
for f in sorted(os.listdir(V)):
    if not f.endswith("_bright.mp4"): continue
    w = f[:-11]; meta = json.load(open(f"captures/walks/{w}/meta.json")); s = w[9:]
    for src, dst in ((f, f"stairs_{s}_bright.mp4"), (f"{w}_vs.mp4", f"stairs_{s}_vs.mp4")): shutil.copy(f"{V}/{src}", f"{C}/{dst}")
    h, o, b = (np.load(f"{D}/{w}_{k}.npz")["disp"].astype(np.float32) for k in ("hailo", "ffs", "ffsbright"))
    do, db = F * B / np.maximum(o, 1e-3), F * B / np.maximum(b, 1e-3); m = v(o) & v(b) & (do > .4) & (do < 6)
    items.append(dict(w=w, s=s, sc=meta["scenario"], n=meta["frames_saved"], sec=meta["active_s"], ch=v(h).mean() * 100, co=v(o).mean() * 100, cb=v(b).mean() * 100, md=float(np.median(np.abs(do - db)[m]))))
items.sort(key=lambda x: (x["sc"], x["w"]))
rows = "".join(f'<div class=v><h3>{i["s"]} &middot; <b>{i["sc"]}</b> <span>{i["n"]} frames, {i["sec"]:.0f} s &middot; picture with a distance: Hailo RAFT {i["ch"]:.0f}%, Fast-FoundationStereo {i["co"]:.0f}%, on brightened input {i["cb"]:.0f}% &middot; median change from brightening {i["md"]:.2f} m &middot; <a href="/comparison/stairs_{i["s"]}_vs.mp4">3-panel video</a> &middot; <a href="/comparison/stairs_{i["s"]}_hailo.mp4">Hailo only</a></span></h3><video controls preload=metadata src="/comparison/stairs_{i["s"]}_bright.mp4"></video></div>' for i in items)
html = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Stair walks: Hailo RAFT vs Fast-FoundationStereo, normal and brightened</title>
<style>body{{font:15px system-ui,sans-serif;background:#111;color:#ddd;margin:0;padding:16px;max-width:1950px;margin:auto}}a{{color:#58a6ff}}.note{{background:#222;border-left:4px solid #e90;padding:8px 12px;margin:10px 0;line-height:1.45}}
.v{{margin:18px 0}}h3{{margin:0 0 6px;font-size:16px}}h3 span{{color:#8b949e;font-weight:400;font-size:13px}}video{{width:100%;background:#000;border-radius:6px}}</style></head><body>
<p><a href="/comparison">&larr; comparison page</a></p><h1>Stair walks: Hailo RAFT vs Fast-FoundationStereo, normal and brightened</h1>
<div class=note>Each video, left to right: the camera's left picture as recorded | <b>RAFT-Stereo on the Hailo-8</b> (int8, the vest's model) | <b>Fast-FoundationStereo</b> (PC, float, 96 disparities, 4 steps) | <b>Fast-FoundationStereo on a brightened copy of the same pictures</b> (per pair: gain to a mean brightness of about 100, at most 8x, then gamma 0.8; the same curve on left and right). Every recorded frame, raw, no temporal filter. Colours: red = near, blue = far, 0.4 to 10 m log scale; grey = no distance (disparity outside 1 to 77 px). Plays at real speed (about 1.7 frames a second).<br>
<b>What the numbers say (all frames):</b> on 7 of the 8 walks brightening changes Fast-FoundationStereo's distances only a little (median 0.04 to 0.09 m) and gives a distance for a few more pixels. On the darkest walk (<i>upstairs-1</i>, 89% of pixels below 20/255, brightened 8x) it changes the map a lot (median 0.79 m) and a distance is found for fewer pixels (87% to 74%); in the frame I looked at (34) the brightened map is mostly "near" and lost the structure the other two agree on. For these frames brightening is not the main problem.<br>
<b>Caveats:</b> no ground truth, so none of this says which map is right; only frames 34 of upstairs-1 and 45 of downstairs-2 were looked at by eye. The float RAFT-Stereo on the PC was not run for these walks. The scenes are dim and some frames are soft or motion-blurred.</div>{rows}{depth_html()}{depth_html(TS.EXTRA, "Rest of today's stairs recordings (2026-12-20)")}</body></html>"""
open(f"{C}/stairs_videos.html", "w").write(html); print(len(items), "walks on the page")
