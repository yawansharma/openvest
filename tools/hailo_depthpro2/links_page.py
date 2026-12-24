#!/usr/bin/env python3
"""Build /comparison/videos.html: one page with every depth video in captures/comparison (run again after adding videos).  usage: links_page.py"""
import os, glob, re, html, time
C = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "captures", "comparison")) + "/"
STAIR = {"walk-upstairs": "Upstairs", "walk-downstairs": "Downstairs"}


def title(f):
    m = re.match(r"dp2s_(\d\d)(\d\d)_(\d\d)(\d\d)\d\d_(.*)\.mp4", f)
    if m:
        mo, day, h, mi, name = m.groups(); s = re.match(r"(walk-(?:upstairs|downstairs))-(\d+)", name)
        return f"{int(day)} December, {h}:{mi} - {STAIR[s.group(1)] + ' ' + s.group(2) if s else name.replace('-', ' ')}"
    return {"dp2s_walk-2-outside.mp4": "16 December - outside walk 2 (covered walkway)"}.get(f, f[:-4])


def section(head, note, files):
    out = [f"<h2>{head} <span class=n>({len(files)})</span></h2><p class=note>{note}</p><div class=grid>"]
    for f in files:
        out.append(f"<div class=v><a href='{f}'>{html.escape(title(f))}</a><video controls preload=none playsinline src='{f}'></video></div>")
    return "".join(out) + "</div>"


files = sorted(os.path.basename(p) for p in glob.glob(C + "*.mp4"))
dp2 = [f for f in files if f.startswith("dp2s_")]
fused = [f for f in files if f.startswith("dav2_raft_")]
page = ("<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Depth videos</title><style>"
        "body{background:#0d1117;color:#e6edf3;font:15px system-ui,sans-serif;margin:16px}a{color:#58a6ff}h1{font-size:22px}h2{font-size:18px;margin:22px 0 2px}.n,.note{color:#9da7b3}.note{margin:2px 0 10px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px}.v a{display:block;margin-bottom:4px}video{width:100%;background:#000}@media(max-width:480px){.grid{grid-template-columns:1fr}}</style></head><body>"
        f"<h1>Depth videos</h1><p><a href='hailo-blog.html'>Write-up: why compiling to a Hailo NPU is hard &rarr;</a></p><p class=note>Updated {time.strftime('%d %B %H:%M')}. Click a title to open the video by itself.</p>"
        + section("Depth Pro 2 Small", "Camera on the left, depth on the right: red is near, dark blue is 10 m or more. Full-precision model run on a GPU, <b>not</b> the Hailo version. The distances are not checked against a tape measure.",
                  sorted(dp2, key=lambda f: (f != "dp2s_walk-2-outside.mp4", f)))
        + section("Depth Anything V2 scaled with RAFT (20 December walks)", "Camera, Depth Anything (no metres), RAFT, and the two fused. No ground truth.", fused)
        + "<p class=note><a href='/comparison'>Back to the comparison page</a></p></body></html>")
open(C + "videos.html", "w").write(page); print("videos.html:", len(dp2), "Depth Pro 2,", len(fused), "fused")
