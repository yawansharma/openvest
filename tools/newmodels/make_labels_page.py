"""Builds /comparison/stairs_labels.html: per-frame "staircase / not" from tools/newmodels/stair_label.py (best feature set) next to the hand labels, with timelines and videos.
usage (from the navigation folder, after stair_label.py feat + eval):  python3 -I tools/newmodels/make_labels_page.py"""
import os, sys, json, subprocess, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); os.chdir(ROOT); sys.path.insert(0, "tools/newmodels")
import stair_label as L
from bright_section import label_html
import today_section as TS
C = "captures/comparison"; SETNAME = "picture + depth (Hailo RAFT)"
R = json.load(open("captures/stairs_labels/results.json")); walks, F = L.load_all(); walks = [w for w in walks if w in R["picture + depth (Hailo RAFT)"]["per_walk"]]; meta = {w: json.load(open(f"captures/walks/{w}/meta.json")) for w in walks}
GREEN, RED, GREY, BLUE = (80, 200, 80), (70, 70, 220), (110, 110, 110), (230, 160, 60)


def timeline(w, path):
    y = F[w]["y"]; pr = np.array(R[SETNAME]["per_walk"][w]["prob"]); pd = np.array(R[SETNAME]["per_walk"][w]["pred"]); n = len(y); cw = max(6, 900 // n); W = cw * n + 120; img = np.full((110, W, 3), 24, np.uint8)
    cv2.putText(img, "hand label", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA); cv2.putText(img, "labeler", (4, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA); cv2.putText(img, "probability", (4, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    for k in range(n):
        x = 100 + k * cw; img[8:32, x:x + cw] = {1: GREEN, 0: (60, 60, 60), -1: (40, 130, 200)}[int(y[k])]
        wrong = y[k] >= 0 and pd[k] != y[k]; img[36:60, x:x + cw] = (GREEN if pd[k] else (60, 60, 60));
        if wrong: img[36:40, x:x + cw] = RED; img[56:60, x:x + cw] = RED
        py = int(104 - 40 * pr[k]); cv2.line(img, (x + cw // 2, 104), (x + cw // 2, py), (200, 200, 120), max(1, cw - 2))
    cv2.line(img, (100, 84), (W - 20, 84), (90, 90, 90), 1); cv2.imwrite(path, img)


def video(w, path):
    y = F[w]["y"]; pr = np.array(R[SETNAME]["per_walk"][w]["prob"]); pd = np.array(R[SETNAME]["per_walk"][w]["pred"]); n = len(y); m = meta[w]; fps = max(1.0, round(m["frames_saved"] / max(m["active_s"], 1e-3), 2))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "656x572", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for k in range(n):
        im = cv2.imread(f"captures/stairs_bright/{w}/left/{k + 1:06d}.jpg"); bar = np.zeros((80, 656, 3), np.uint8)
        hl = {1: ("hand label: STAIRCASE", GREEN), 0: ("hand label: no staircase", (170, 170, 170)), -1: ("hand label: unsure (not scored)", (40, 150, 230))}[int(y[k])]
        cv2.putText(bar, hl[0], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hl[1], 1, cv2.LINE_AA)
        ok = y[k] < 0 or pd[k] == y[k]; cv2.putText(bar, f"labeler: {'STAIRCASE' if pd[k] else 'no staircase'}  (p={pr[k]:.2f})" + ("" if ok else "   <- differs"), (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN if pd[k] else (170, 170, 170), 1, cv2.LINE_AA)
        if not ok: cv2.rectangle(bar, (0, 0), (655, 79), (60, 60, 230), 3)
        cv2.putText(im, f"frame {k + 1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA); ff.stdin.write(np.vstack([im, bar]).tobytes())
    ff.stdin.close(); ff.wait()


rows = ""; walkrows = ""
for w in walks:
    s = w[9:]; timeline(w, f"{C}/stairs_labels_{s}.png"); video(w, f"{C}/stairs_labels_{s}.mp4"); sc = R[SETNAME]["per_walk"][w]["smoothed"]; n1 = sc["tp"] + sc["fn"]; n0 = sc["fp"] + sc["tn"]
    walkrows += f'<tr><td>{s}</td><td>{meta[w]["scenario"]}</td><td>{sc["acc"]:.0%}</td><td>{sc["tp"]}/{n1}</td><td>{sc["fp"]}/{n0}</td></tr>'
    rows += f'<div class=v><h3>{s} &middot; <b>{meta[w]["scenario"]}</b> <span>accuracy {sc["acc"]:.0%}, staircase frames found {sc["tp"]}/{n1}, false alarms {sc["fp"]}/{n0}</span></h3><img src="/comparison/stairs_labels_{s}.png"><video controls preload=metadata src="/comparison/stairs_labels_{s}.mp4"></video></div>'
setrows = "".join(f'<tr{" class=best" if k == SETNAME else ""}><td>{k}</td><td>{v["pooled"]["raw"]["acc"]:.0%}</td><td>{v["pooled"]["smoothed"]["acc"]:.0%}</td><td>{v["pooled"]["smoothed"]["prec"]:.0%}</td><td>{v["pooled"]["smoothed"]["rec"]:.0%}</td><td>{v["pooled"]["smoothed"]["f1"]:.2f}</td></tr>' for k, v in R.items())
nst = sum(int((F[w]["y"] == 1).sum()) for w in walks); nno = sum(int((F[w]["y"] == 0).sum()) for w in walks); nun = sum(int((F[w]["y"] == -1).sum()) for w in walks)
html = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Staircase / not, per frame, no neural network</title>
<style>body{{font:15px system-ui,sans-serif;background:#111;color:#ddd;margin:0;padding:16px;max-width:1000px;margin:auto}}a{{color:#58a6ff}}.note{{background:#222;border-left:4px solid #e90;padding:8px 12px;margin:10px 0;line-height:1.45}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border-bottom:1px solid #333;padding:4px 10px;text-align:left}}tr.best td{{color:#7ee787}}.v{{margin:22px 0}}h3{{margin:0 0 6px;font-size:16px}}h3 span{{color:#8b949e;font-weight:400;font-size:13px}}img,video{{width:100%;background:#000;border-radius:6px;margin-top:6px}}</style></head><body>
<p><a href="/comparison/stairs_videos.html">&larr; depth videos</a> &middot; <a href="/comparison">comparison page</a></p><h1>Staircase in view, yes or no, per frame (no neural network)</h1>
<div class=note><b>What this is.</b> For every recorded frame of the 8 stair walks (537 frames) the labeler says "staircase" or "no staircase" from hand-made features and a small logistic regression (numpy). Picture features: share of horizontal edges, regular spacing of horizontal edge bands, near-horizontal and diagonal (handrail) lines. Depth features: horizontal step-edges in the disparity map, how much of the lower image lies on one flat plane, depth of the bottom rows, and the v-disparity cues. A 5-frame median smooths the answer.<br>
<b>How it is scored.</b> Leave-one-walk-out: weights are learned on 7 walks and the 8th is labelled; every walk takes a turn, so no walk is scored on itself.<br>
<b>The ground truth is not independent.</b> There are no real labels yet. I labelled the frames myself by eye from contact sheets of the brightened pictures: <b>{nst}</b> staircase frames, <b>{nno}</b> no-staircase frames, <b>{nun}</b> unsure (left out). Boundaries are good to about 2 frames, and judgement calls (a landing beside a flight, rails with no visible steps) may differ from yours. Always guessing "staircase" would score {nst/(nst+nno):.0%}.</div>
<h2>Results by feature set</h2><table><tr><th>features</th><th>per-frame accuracy</th><th>accuracy after smoothing</th><th>precision</th><th>recall</th><th>F1</th></tr>{setrows}</table>
<h2>Per walk (picture + depth, Hailo RAFT)</h2><table><tr><th>walk</th><th>type</th><th>accuracy</th><th>staircase frames found</th><th>false alarms</th></tr>{walkrows}</table>
<div class=note><b>What stands out.</b> Up-stairs walks are labelled much better than down-stairs walks (up-stairs-3 and -4 about 90%; down-stairs-5 finds none of its staircase frames). From the top of a flight going down the picture shows handrails and a far floor, not the row of horizontal step edges these features look for. False alarms come from tiled or glossy floors with regular lines. Weak features are listed in the code header; the best single ones were the count of horizontal line rows, the horizontal edge share and the diagonal (handrail) lines. Fast-FoundationStereo depth did not beat the Hailo RAFT depth here.</div>
<h2>Frame by frame</h2><div class=note>Timeline: top row = my hand label (green = staircase, dark = none, orange = unsure), second row = the labeler (green = staircase; a red edge marks a difference from my label on a scored frame), bars = probability (line = 0.5). The videos show the brightened picture (the labeler itself used the original frames) with both labels underneath; a red frame means they differ.</div>{rows}{label_html()}{TS.live_html()}</body></html>"""
open(f"{C}/stairs_labels.html", "w").write(html); print("page written")
