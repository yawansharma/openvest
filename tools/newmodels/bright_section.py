"""Page sections for the three bright-light walks of 2026-12-20 (trimmed to 70 / 50 / 60 s):  depth videos (left | RAFT on Hailo | Fast-FoundationStereo) for stairs_videos.html
and staircase-detection videos + timelines for stairs_labels.html.  Fast-FoundationStereo panels / labelers appear as soon as captures/stairs_depth/<walk>_ffs.npz exists.
Used by make_stairs_page.py and make_labels_page.py:   from bright_section import depth_html, label_html"""
import os, sys, json, subprocess, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); os.chdir(ROOT)
C = "captures/comparison"; D = "captures/stairs_depth"; V = D + "/videos"; LAB = "captures/stairs_labels"
WALKS = ["20261220_141430_walk-1", "20261220_142118_walk-2", "20261220_145453_walk"]; CUT = {"20261220_141430_walk-1": "first 70 s", "20261220_142118_walk-2": "first 50 s", "20261220_145453_walk": "first 60 s"}
S_HAILO, S_FFS = "picture + depth (Hailo RAFT)", "picture + depth (Fast-FoundationStereo)"
GREEN = (80, 200, 80)
meta = lambda w: json.load(open(f"captures/stairs_trim/{w}/meta.json")); has_ffs = lambda w: os.path.exists(f"{D}/{w}_ffs.npz")
V_ = lambda d: (d > 1) & (d < 77)


def depth_video(w):
    out = f"{V}/{w}_vs.mp4"; args = [f"RAFT-Stereo on Hailo-8 (int8)={D}/{w}_hailo.npz"] + ([f"Fast-FoundationStereo (PC, float)={D}/{w}_ffs.npz"] if has_ffs(w) else [])
    subprocess.run(["nice", "-n", "10", sys.executable, "-I", "tools/newmodels/walk_video_panels.py", f"captures/stairs_trim/{w}", out, w] + args, check=True, capture_output=True)
    dst = f"{C}/stairs_{w[9:]}_vs.mp4"; open(dst, "wb").write(open(out, "rb").read()); return dst


def depth_html(walks=None, heading=None):
    walks = walks or WALKS; rows = ""
    for w in walks:
        if not os.path.exists(f"{D}/{w}_hailo.npz"): continue
        depth_video(w); m = meta(w); h = np.load(f"{D}/{w}_hailo.npz")["disp"].astype(np.float32); cov = f'Hailo RAFT {V_(h).mean()*100:.0f}%'
        if has_ffs(w): cov += f', Fast-FoundationStereo {V_(np.load(f"{D}/{w}_ffs.npz")["disp"].astype(np.float32)).mean()*100:.0f}%'
        rows += f'<div class=v><h3>{w[9:]} &middot; <b>{m["scenario"]}</b> <span>{CUT.get(w, "full recording")} ({m["frames_saved"]} frames, {m["active_s"]:.0f} s) &middot; picture with a distance: {cov}</span></h3><video controls preload=metadata src="/comparison/stairs_{w[9:]}_vs.mp4"></video></div>'
    miss = "" if all(has_ffs(w) for w in walks) else " <b>Fast-FoundationStereo is not in these videos yet</b> (its depth files have not been produced for these walks)."
    if heading: return f"""<h2>{heading}</h2><div class=note>The other stairs recordings of 2026-12-20, full length, same camera set-up (levelled). Panels: the camera's left picture | RAFT-Stereo on the Hailo-8. Same colours and scale as above. Real speed.{miss} No ground truth.</div>{rows}"""
    return f"""<h2>Bright-light recordings, 2026-12-20 (camera levelled)</h2><div class=note>Three new recordings in good light, with the camera levelled (saved height 1.19 m, tilt 28&deg;, roll 4&deg;). Trimmed as requested: the up walk to its first 70 s, the two down walks to their first 50 s and 60 s. Panels: the camera's left picture | RAFT-Stereo on the Hailo-8 | Fast-FoundationStereo (PC). Same colours and scale as above. Real speed (about 1.8 frames a second).{miss} No ground truth.</div>{rows}"""


def timeline(w, path, rows):
    """rows: list of (name, pred list) ; hand label always on top"""
    y = np.array(json.load(open(f"{LAB}/hand_labels.json"))["walks"][w]); n = len(y); cw = max(5, 900 // n); W = cw * n + 120; H = 12 + 28 * (1 + len(rows)) + 50; img = np.full((H, W, 3), 24, np.uint8)
    cv2.putText(img, "hand label", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    for k in range(n): img[8:32, 100 + k * cw:100 + (k + 1) * cw] = {1: GREEN, 0: (60, 60, 60), -1: (40, 130, 200)}[int(y[k])]
    for r, (name, pred, prob) in enumerate(rows):
        y0 = 36 + r * 28; cv2.putText(img, name, (4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        for k in range(n):
            x = 100 + k * cw; img[y0:y0 + 24, x:x + cw] = GREEN if pred[k] else (60, 60, 60)
            if y[k] >= 0 and pred[k] != y[k]: img[y0:y0 + 4, x:x + cw] = (70, 70, 220); img[y0 + 20:y0 + 24, x:x + cw] = (70, 70, 220)
    cv2.imwrite(path, img)


def label_video(w, path, rows):
    y = np.array(json.load(open(f"{LAB}/hand_labels.json"))["walks"][w]); n = len(y); m = meta(w); fps = max(1.0, round(m["frames_saved"] / max(m["active_s"], 1e-3), 2)); H = 40 + 30 * (1 + len(rows))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"656x{492 + H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for k in range(n):
        im = cv2.imread(f"captures/stairs_trim/{w}/left/{k + 1:06d}.jpg"); bar = np.zeros((H, 656, 3), np.uint8); differs = False
        hl = {1: ("hand label: STAIRCASE", GREEN), 0: ("hand label: no staircase", (170, 170, 170)), -1: ("hand label: unsure (not scored)", (40, 150, 230))}[int(y[k])]; cv2.putText(bar, hl[0], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hl[1], 1, cv2.LINE_AA)
        for r, (name, pred, prob) in enumerate(rows):
            ok = y[k] < 0 or pred[k] == y[k]; differs |= not ok
            cv2.putText(bar, f"{name}: {'STAIRCASE' if pred[k] else 'no staircase'} (p={prob[k]:.2f})" + ("" if ok else "  <- differs"), (10, 54 + 30 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN if pred[k] else (170, 170, 170), 1, cv2.LINE_AA)
        if differs: cv2.rectangle(bar, (0, 0), (655, H - 1), (60, 60, 230), 3)
        cv2.putText(im, f"frame {k + 1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA); ff.stdin.write(np.vstack([im, bar]).tobytes())
    ff.stdin.close(); ff.wait()


def label_html():
    R = json.load(open(f"{LAB}/results_all.json")); rows_html = ""; tab = ""
    for k in (S_HAILO, S_FFS):
        h = R.get(k, {}).get("holdout")
        if h: p = h["pooled"]; tab += f'<tr><td>{k}</td><td>{p["acc"]:.0%}</td><td>{p["prec"]:.0%}</td><td>{p["rec"]:.0%}</td><td>{p["f1"]:.2f}</td><td>{R[k]["lowo"]["pooled"]["acc"]:.0%} ({R[k]["lowo"]["n_walks"]} walks)</td></tr>'
    for w in WALKS:
        rr = []
        for nm, k in (("labeler (Hailo depth)", S_HAILO), ("labeler (FFS depth)", S_FFS)):
            h = R.get(k, {}).get("holdout")
            if h and w in h["per_walk"]: v = h["per_walk"][w]; rr.append((nm, v["pred"], v["prob"]))
        if not rr: continue
        s = w[9:]; timeline(w, f"{C}/stairs_labels_{s}.png", rr); label_video(w, f"{C}/stairs_labels_{s}.mp4", rr); h = R[S_HAILO]["holdout"]["per_walk"][w]["smoothed"]; n1 = h["tp"] + h["fn"]; n0 = h["fp"] + h["tn"]
        rows_html += f'<div class=v><h3>{s} &middot; <b>{meta(w)["scenario"]}</b> <span>{CUT[w]} &middot; with Hailo depth: accuracy {h["acc"]:.0%}, staircase frames found {h["tp"]}/{n1}, false alarms {h["fp"]}/{n0}</span></h3><img src="/comparison/stairs_labels_{s}.png"><video controls preload=metadata src="/comparison/stairs_labels_{s}.mp4"></video></div>'
    miss = "" if all(has_ffs(w) for w in WALKS) else " The Fast-FoundationStereo version is not included yet (no depth files for these walks)."
    return f"""<h2>Bright-light recordings, 2026-12-20: held-out test</h2><div class=note>The labeler was trained <b>only on the eight dim-light walks of 2026-12-19</b> and then labelled these three bright-light walks (trimmed to the first 70 / 50 / 60 s), which it had never seen. Scored against my by-eye labels of these frames (same caveats as above: not independent, unsure frames left out).{miss}</div>
<table><tr><th>features</th><th>accuracy (held-out)</th><th>precision</th><th>recall</th><th>F1</th><th>leave-one-walk-out, all walks</th></tr>{tab}</table>{rows_html}"""
