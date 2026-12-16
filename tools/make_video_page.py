"""Writes captures/comparison/video_comparison.html and links it from index.html.  usage: make_video_page.py <comparison_dir> <info.json>
info.json = [{"file": "walk_x.mp4", "title": "...", "note": "...", "frames": N, "fps": f, "seconds": s}, ...]   (safe to re-run)"""
import sys, re, json, html
d = sys.argv[1].rstrip("/"); V = json.load(open(sys.argv[2])); idx = open(d + "/index.html").read(); style = re.search(r"<style>.*?</style>", idx, re.S).group(0)
body = ["<h1>Depth-map videos of outdoor walks: RAFT-Stereo vs Fast-FoundationStereo</h1>",
 "<div class=note>Each video is one recorded walk. Left: the rectified left camera picture. Middle: RAFT-Stereo (realtime weights, float, run on the 20-core PC). Right: Fast-FoundationStereo (official 20-30-48 weights, 96 disparities, 4 refinement steps, run on the 20-core PC). "
 "Colours are the same as the other comparison pages: red = near, blue = far, 0.4 to 10 m, depth = focal length x baseline / disparity; grey = no distance (disparity outside 1 to 77 px, i.e. nearer than 0.42 m or not found). "
 "Every second recorded frame is used (the recordings are about 9 frames a second), and the video plays at the walk's real speed. Neither network was trained on these cameras, and there is <b>no ground truth</b>: these videos show how the maps look and how steady they are, not which one is more accurate. "
 "Both run on the PC, not on the vest (on the Hailo-8, RAFT reaches about 3 frames a second; Fast-FoundationStereo is not on the Hailo).</div>"]
for v in V:
    body.append(f"<div class=f><h2 style='font-size:17px;margin:4px 0'>{html.escape(v['title'])} <span class=tag>{v['frames']} frames, {v['seconds']:.0f} s</span></h2><div style='color:#9da7b3;margin:2px 0 6px'>{html.escape(v['note'])}</div>"
                f"<video controls preload=metadata muted loop playsinline style='width:100%;max-width:1440px;background:#000' src='{v['file']}'></video></div>")
import os
BJ = d + "/blur_info.json"                                         # optional: blur-hold demo section {intro, items:[{file,title,note}]}
if os.path.exists(BJ):
    B = json.load(open(BJ)); body.append("<h1 style='margin-top:28px'>Blur test: hold the last sharp depth map</h1><div class=note>" + B["intro"] + "</div>")
    for v in B["items"]:
        body.append(f"<div class=f><h2 style='font-size:17px;margin:4px 0'>{html.escape(v['title'])}</h2><div style='color:#9da7b3;margin:2px 0 6px'>{v['note']}</div>"
                    f"<video controls preload=metadata muted loop playsinline style='width:100%;max-width:1440px;background:#000' src='{v['file']}'></video></div>")
open(d + "/video_comparison.html", "w").write("<!doctype html><meta charset=utf-8><base href='/comparison/'><meta name=viewport content='width=device-width,initial-scale=1'><title>Depth-map videos: RAFT vs Fast-FoundationStereo</title>" + style + "<body><p><a href=index.html style='color:#58a6ff'>&larr; back to the comparison page</a></p>" + "".join(body) + "</body>")
link = "<!--VIDLINK--><p style='margin:8px 14px'><a href=video_comparison.html style='color:#58a6ff;font-size:16px'>Depth-map videos of outdoor walks (RAFT vs Fast-FoundationStereo) &rarr;</a></p><!--/VIDLINK-->"
idx = re.sub(r"<!--VIDLINK-->.*?<!--/VIDLINK-->", "", idx, flags=re.S); idx = idx.replace("</style>", "</style>" + link, 1)
open(d + "/index.html", "w").write(idx); print("page written,", len(V), "videos")
