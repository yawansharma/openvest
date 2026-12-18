"""Copy the finished walk videos from the 20-core PC and (re)build /comparison/video_comparison.html.  usage: publish_videos.py   (safe to re-run as more videos finish)"""
import os, subprocess, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); CMP = HERE + "/../captures/comparison"; R = "user@offline-pc:openvest_offline/walkvid/"
WALKS = [("20261214_130713_walk_ground", "Courtyard: tables, a pillar and a planter", "Walking past tables and chairs towards a pillar in a courtyard."),
         ("20261214_130927_walk_3", "Garden stone path (first part of a long walk)", "Stone slabs past potted plants, a low building wall on the right. Only the first 250 sampled frames of this 155 s recording are shown."),
         ("20261214_135539_walk-7", "Covered walkway beside the courtyard", "Walkway with people sitting at a table, pillars, plants and a ramp on the right."),
         ("20261214_135631_walk-8", "Courtyard stone path", "Stepping stones and plants, building on the left."),
         ("20261214_135830_walk-9", "Trees and bare ground", "Trees and sandy ground under an overhang (the walk with the far-away trees)."),
         ("20261214_135952_walk-10", "Open ground with a wooden pergola and trees", "Bare ground, a tree on the left, a concrete pillar and a wooden pergola, with trees further away and bright sky."),
         ("20261216_161205_walk-1-left", "Left obstacles, walk 1: dark indoor corridor (exposure cap 16 ms)", "Dark indoor corridor with a white board on the left and desks on the right. Recorded with the exposure cap on (16 ms shutter, gain about 9.8), so the picture is dim. The blur gate drops 21% of this walk's frames. Plays at the vest's real speed (about 5 pictures a second, every 2nd one shown)."),
         ("20261216_161457_walk-2-left", "Left obstacles, walk 2: glass doors (exposure cap 16 ms)", "Walks up to a pair of glass doors with metal handles (about 1 m away in the frame checked). Glass has no texture to match, so both models give a smooth slope there. Exposure cap on (16 ms). The blur gate drops 19% of this walk's frames. Real speed, every 2nd frame shown."),
         ("20261216_161723_walk-3-left", "Left obstacles, walk 3: garden stone path (exposure cap 16 ms)", "Stone slabs and pots on a red-earth path, a low building wall on the right, bright sky at the top left. Exposure cap on (16 ms). The blur gate drops 29% of this walk's frames. Real speed, every 2nd frame shown."),
         ("20261216_163705_walk-outside", "Outside walk 1, first 90 s (exposure cap 16 ms)", "Outside, past a planter and a glass building; only the first 90 s are shown. In the frame I checked (141) both models show the dark ledge in front as near; RAFT is blocky, Fast-FoundationStereo smoother. Blur gate flagged 3.6 % of frames over the whole walk, gain 5.8. No ground truth."),
         ("20261216_164154_walk-2-outside", "Outside walk 2 (exposure cap 16 ms)", "Covered walkway with a railing and chairs on the left. In the frame I checked (139) both models place the chairs at about 1.5-2 m and the railing as the nearest thing; the far end is grey (no distance). Blur gate flagged 19.3 % of frames, gain 3.8. No ground truth.")]
os.makedirs(CMP, exist_ok=True); info = []
log = subprocess.run(["ssh", "user@offline-pc", "cat openvest_offline/walkvid/render.log openvest_offline/walkvid/render_l.log openvest_offline/walkvid/render_o.log"], capture_output=True, text=True).stdout  # only finished renders have a "wrote" line
for w, title, note in WALKS:
    name = f"walk_{w[9:]}.mp4"
    if f"wrote walkvid/{w}.mp4" not in log: continue
    if subprocess.run(["scp", "-q", R + w + ".mp4", f"{CMP}/{name}"], stderr=subprocess.DEVNULL).returncode != 0: continue
    p = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,r_frame_rate", "-of", "json", f"{CMP}/{name}"]))["streams"][0]
    n = int(p["nb_frames"]); a, b = p["r_frame_rate"].split("/"); fps = float(a) / float(b)
    info.append(dict(file=name, title=title, note=note, frames=n, fps=fps, seconds=n / fps))
json.dump(info, open(HERE + "/../captures/comparison/video_info.json", "w"), indent=1)
subprocess.run(["python3", HERE + "/make_video_page.py", CMP, CMP + "/video_info.json"], check=True); print([i["file"] for i in info])
