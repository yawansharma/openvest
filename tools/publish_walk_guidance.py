"""Copy the per-walk guidance videos (camera | obstacle detection | RAFT depth + the vest's sounds) from the 20-core PC and build /comparison/walk_guidance.html.  usage: publish_walk_guidance.py"""
import os, json, subprocess, re, html
HERE = os.path.dirname(os.path.abspath(__file__)); CMP = HERE + "/../captures/comparison"; R = "user@offline-pc:openvest_offline/walk_videos/"
WALKS = [("20261216_161205_walk-1-left", "Walk 1 (left obstacles): dark indoor corridor"),
         ("20261216_161457_walk-2-left", "Walk 2 (left obstacles): glass doors"),
         ("20261216_161723_walk-3-left", "Walk 3 (left obstacles): garden stone path"),
         ("20261216_163705_walk-outside", "Outside walk 1 (first 90 s of recording)"),
         ("20261216_164154_walk-2-outside", "Outside walk 2: covered walkway")]
def fetch(suf, pre):
    out = []
    for w, title in WALKS:
        n = f"{pre}_{w[9:]}.mp4"
        if subprocess.run(["scp", "-q", R + w + suf + ".mp4", f"{CMP}/{n}"]).returncode or subprocess.run(["scp", "-q", R + w + suf + ".json", f"{CMP}/{n[:-4]}.json"]).returncode: continue
        out.append((n, title, json.load(open(f"{CMP}/{n[:-4]}.json"))))
    return out
info = fetch("_guidance", "guidance"); info_ffs = fetch("_ffs_guidance", "guidance_ffs"); info_rda = fetch("_raft_da_guidance", "guidance_raft_da"); info_fda = fetch("_ffs_da_guidance", "guidance_ffs_da")
idx = open(CMP + "/index.html").read(); style = re.search(r"<style>.*?</style>", idx, re.S).group(0)
body = ["<h1>Walk videos with the vest's guidance sounds (RAFT-Stereo depth)</h1>",
 "<div class=note><b>Put on headphones</b>: the beeps are left / right / both ears, exactly as the vest plays them. Each video is one recorded walk (exposure cap 16 ms, so indoor pictures are dark). "
 "<b>Left</b>: the camera picture as recorded. <b>Middle</b>: obstacle detection on the level, undistorted picture: <span style='color:#f55'>red</span> = the obstacle the vest is beeping for, <span style='color:#fd0'>yellow</span> = seen but too far or beside the path, so silent. "
 "<b>Right</b>: RAFT-Stereo depth (red 0.4 m to blue 10 m, grey = no value). <b>Bottom</b>: which ear beeps, the obstacle distance and pitch, and a timeline of the whole walk.<br><br>"
 "<b>How the sound was made:</b> the vest's own logic (obstacle finder, camera levelling, gate, steering and arbiter) was run on the saved frames using RAFT depth, then the vest's own audio engine was run on the recorded time stamps: spatial beeps only (nearer = higher pitch and louder, faster beeps when urgent, one obstacle at a time). The spoken guidance the vest can add (&quot;Move slightly left&quot; and similar) is left out of these videos. "
 "<b>Caveats:</b> RAFT-Stereo here is the float model run offline on the PC, not the live vest (the live vest still uses raw stereo unless the RAFT switch is on, and the Hailo version of RAFT is slower and differs); the blur check is off, as on the review page; "
 "RAFT ran on every second recorded frame (about 2 to 5 depth maps a second), so the depth panel updates less often than the picture and the label shows which RAFT frame it comes from. There is no ground truth: the beeps show what the vest logic does with RAFT depth, <b>not</b> that every beep was right. "
 "A long pause in a recording is cut to one second (noted on the picture).</div>"]
def cards(info):
  for n, title, j in info:
      b = j["frames_beeping"]; m = j["frames_with_move_or_stop"]; N = j["recorded_frames"]
      body.append(f"<div class=f><h2 style='font-size:17px;margin:4px 0'>{html.escape(title)} <span class=tag>{j['seconds']:.0f} s, {N} recorded frames</span></h2>"
                  f"<div style='color:#9da7b3;margin:2px 0 6px'>Beeping on {b} of {N} frames."
                  + (" Recording pause cut at %s s (%s s long)." % (j['recording_pauses_cut'][0][0], j['recording_pauses_cut'][0][1]) if j.get('recording_pauses_cut') else "") + "</div>"
                  f"<video controls preload=metadata playsinline style='width:100%;max-width:1680px;background:#000' src='{n}'></video></div>")
cards(info)
body.append("<h1 style='margin-top:30px'>The same walks with Fast-FoundationStereo depth</h1><div class=note>Identical in every other way: same frames, same obstacle finder, same gate, same audio engine, same colours. Only the depth map comes from Fast-FoundationStereo (official 20-30-48 weights, run offline on the PC, every second recorded frame) instead of RAFT-Stereo. Neither network was trained on these cameras and there is no ground truth, so a difference in beeps between the two sets of videos shows the models disagree, not which one is right. Fast-FoundationStereo is not on the vest hardware.</div>")
cards(info_ffs)
body.append("<h1 style='margin-top:30px'>Fusion: beep only where the stereo depth AND Depth Anything V2 both say it is near</h1><div class=note>Same walks, same logic, beeps only. A beep is allowed only if the obstacle the stereo depth found lies inside the <b>nearest 35%</b> of the picture according to Depth Anything V2 (small model on the Hailo-8, the vest's own neural check; its map has no metres, so it can only say what is nearer than the rest). The cyan line on the middle picture outlines that nearest 35%. An obstacle outside it stays yellow and silent. Where Depth Anything V2 disagrees with the stereo, the beep is dropped. Two sets: first with RAFT-Stereo, then with Fast-FoundationStereo. Compare with the plain videos above to see which beeps the fusion removed. Still no ground truth: fewer beeps is not automatically better.</div><h2 style='margin:14px'>RAFT-Stereo + Depth Anything V2</h2>")
cards(info_rda)
body.append("<h2 style='margin:14px'>Fast-FoundationStereo + Depth Anything V2</h2>")
cards(info_fda)
open(CMP + "/walk_guidance.html", "w").write("<!doctype html><meta charset=utf-8><base href='/comparison/'><meta name=viewport content='width=device-width,initial-scale=1'><title>Walk videos with guidance sounds</title>" + style + "<body><p><a href=index.html style='color:#58a6ff'>&larr; comparison</a></p>" + "".join(body))
link = "<!--WGLINK--><p style='margin:8px 14px'><a href=walk_guidance.html style='color:#58a6ff;font-size:16px'>Walk videos with the vest's guidance sounds (RAFT depth, obstacle detection, audio) &rarr;</a></p><!--/WGLINK-->"
idx = re.sub(r"<!--WGLINK-->.*?<!--/WGLINK-->", "", idx, flags=re.S); open(CMP + "/index.html", "w").write(idx.replace("</style>", "</style>" + link, 1)); print([i[0] for i in info])
