"""Blur fix "hold the last sharp depth map": raw per-frame depth vs depth with hold, for RAFT-Stereo and Fast-FoundationStereo, on one stretch of a walk.  usage:
  blur_hold_video.py <walk_dir> <raft.npz> <ffs.npz> <out.mp4> <out_stats.json> [--hold=3] [--png=frame.png]
raft.npz / ffs.npz: consecutive frames (stride 1) from walk_depth.py.  Blurred = the vest's own BlurGate (nav/quality.py), run from frame 1 of the walk.
Hold rule: when a frame is blurred, show the depth map of the last SHARP frame for at most --hold frames (age counted from the sharp frame); after that show "no data" (never an old map for long).
Plays at HALF speed so the episodes can be followed.  Colours as on the other comparison pages (turbo, red = near, 0.4-10 m, grey = no distance).
Stats (plain counts, no ground truth): for blurred runs of <= hold frames, how far the raw blurred map and the held map are from the average of the sharp frames before and after the run."""
import os, sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
from nav.quality import BlurGate
wd, fr, ff, out, outj = (sys.argv[i] for i in range(1, 6)); wd = wd.rstrip("/")
HOLD = next((int(a[7:]) for a in sys.argv if a.startswith("--hold=")), 3); png = next((a[6:] for a in sys.argv if a.startswith("--png=")), None)
R, Fq = np.load(fr), np.load(ff); assert (R["ids"] == Fq["ids"]).all(); ids = [int(i) for i in R["ids"]]; assert ids == list(range(ids[0], ids[0] + len(ids)))
FB = 537.0 * 0.06; DMIN, DMAX = 0.4, 10.0; PW, PH = 480, 360; N = len(ids)
meta = json.load(open(wd + "/meta.json")); fps_src = meta["frames_saved"] / max(meta["active_s"], 1e-3); fps = round(fps_src / 2, 2)
bg = BlurGate(); flag = {}; sharp = {}
for i in range(1, ids[-1] + 1):
    b, v = bg.update(cv2.cvtColor(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.COLOR_BGR2GRAY)); flag[i] = bool(b); sharp[i] = v
bl = [flag[i] for i in ids]
def depth(d): d = np.nan_to_num(d.astype(np.float32)); ok = (d > 1) & (d < 77); return np.where(ok, FB / np.maximum(d, 1e-3), np.nan)
def hold_plan(bl):
    """-> per frame (source index, age); source None = no data"""
    plan = []; last = None
    for k, b in enumerate(bl):
        if not b: last = k; plan.append((k, 0))
        else: age = k - last if last is not None else None; plan.append((last, age) if (last is not None and age <= HOLD) else (None, age))
    return plan
plan = hold_plan(bl)
# ---- stats on blurred runs the hold can bridge
def stats(M):
    D = [depth(M["disp"][k]) for k in range(N)]; res = dict(raw=[], held=[]); k = 0
    near = lambda dp: float(np.mean(dp[59:][np.isfinite(dp[59:])] < 1.0)) if np.isfinite(dp[59:]).any() else float("nan")    # share of pixels with a distance that are nearer than 1 m
    plan_ = hold_plan(bl); n_sharp = [near(D[q]) for q in range(N) if not bl[q]]; n_raw = [near(D[q]) for q in range(N) if bl[q]]; n_held = [near(D[plan_[q][0]]) for q in range(N) if bl[q] and plan_[q][0] is not None]
    while k < N:
        if bl[k]:
            j = k
            while j < N and bl[j]: j += 1
            if j - k <= HOLD and k > 0 and j < N:
                ref = np.sqrt(D[k - 1] * D[j])                                              # what the sharp frames either side imply
                for q in range(k, j):
                    for name, dm in (("raw", D[q]), ("held", D[k - 1])):
                        ok = np.isfinite(ref) & np.isfinite(dm)
                        if ok.sum() > 2000: res[name].append(float(np.median(np.abs(np.log(dm[ok] / ref[ok])))))
            k = j
        else: k += 1
    f = lambda x: float(np.nanmean(x)) if len(x) else None
    return dict(frames_compared=len(res["raw"]), raw_change=f(res["raw"]), held_change=f(res["held"]), near1m_sharp_frames=f(n_sharp), near1m_blurred_raw=f(n_raw), near1m_blurred_held=f(n_held))
runs = []; k = 0
while k < N:
    if bl[k]:
        j = k
        while j < N and bl[j]: j += 1
        runs.append(j - k); k = j
    else: k += 1
S = dict(first_file=ids[0], frames=N, blurred=int(sum(bl)), runs=runs, hold=HOLD, runs_bridged=sum(1 for r in runs if r <= HOLD), frames_in_long_runs=int(sum(r for r in runs if r > HOLD)),
         frames_no_data=int(sum(1 for p in plan if p[0] is None)), frames_held=int(sum(1 for p in plan if p[0] is not None and p[1] > 0)), raft=stats(R), ffs=stats(Fq), seconds_per_frame=1 / fps_src)
json.dump(S, open(outj, "w"), indent=1); print(json.dumps(S))
if "--stats-only" in sys.argv: sys.exit(0)
# ---- video
def colour(dp):
    ok = np.isfinite(dp); d = np.where(ok, dp, DMAX); t = np.clip((np.log(d) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1); im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im
def label(img, text, col=(255, 255, 255), bgc=(0, 0, 0)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), bgc, -1); cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA); return img
def panel(dp): return cv2.resize(colour(dp), (PW, PH), interpolation=cv2.INTER_NEAREST)
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); DR = [depth(R["disp"][k]) for k in range(N)]; DF = [depth(Fq["disp"][k]) for k in range(N)]
bar = np.zeros((26, 3 * PW, 3), np.uint8); bar[3:13, 10:-10] = cv2.applyColorMap((255 * (1 - np.linspace(0, 1, 3 * PW - 20))).astype(np.uint8)[None].repeat(10, 0), cv2.COLORMAP_TURBO)
for m in (0.4, 0.5, 1, 2, 3, 5, 10):
    x = 10 + int((np.log(m) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)) * (3 * PW - 21)); cv2.putText(bar, f"{m:g} m", (min(x, 3 * PW - 50), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
def strip(k):
    im = np.full((PH, PW, 3), 24, np.uint8); x0, x1, y0, y1 = 36, PW - 8, 60, PH - 40; w = (x1 - x0) / N; top = 60.0
    for q in range(N):
        v = min(sharp[ids[q]], top); h = int((y1 - y0) * v / top); col = (60, 60, 230) if bl[q] else (110, 170, 110)
        cv2.rectangle(im, (int(x0 + q * w), y1 - h), (max(int(x0 + (q + 1) * w) - 1, int(x0 + q * w) + 1), y1), col, -1)
    ya = y1 - int((y1 - y0) * 15 / top); cv2.line(im, (x0, ya), (x1, ya), (200, 200, 200), 1); cv2.putText(im, "15", (10, ya + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    xc = int(x0 + (k + 0.5) * w); cv2.line(im, (xc, y0 - 6), (xc, y1 + 6), (255, 255, 255), 2)
    cv2.putText(im, "sharpness of each frame (red = vest says blurred)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(im, f"file {ids[0]}", (x0, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1); cv2.putText(im, f"file {ids[-1]}", (x1 - 70, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(im, f"hold limit: {HOLD} frames = {HOLD / fps_src:.2f} s", (x0, y1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1); return label(im, "sharpness over this stretch")
def held_panel(D, k):
    src, age = plan[k]
    if src is None:
        im = np.full((PH, PW, 3), 40, np.uint8); label(im, "WITH HOLD: no data (blurred too long)", (255, 255, 255), (0, 0, 160)); cv2.putText(im, "NO DATA", (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (90, 90, 255), 3, cv2.LINE_AA); return im
    im = panel(D[src])
    if age == 0: return label(im, "WITH HOLD: this frame (sharp)")
    cv2.rectangle(im, (0, 0), (PW - 1, PH - 1), (0, 160, 255), 5); return label(im, f"WITH HOLD: old map, frame {ids[src]} (age {age} = {age / fps_src:.2f} s)", (255, 255, 255), (0, 110, 200))
ffp = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * PW}x{2 * PH + 26}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for k, i in enumerate(ids):
    l, _ = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); lp = cv2.resize(l, (PW, PH), interpolation=cv2.INTER_AREA)
    label(lp, f"left camera  file {i}   {'BLURRED' if bl[k] else 'sharp'}  (sharpness {sharp[i]:.0f})", (255, 255, 255), (0, 0, 160) if bl[k] else (0, 110, 0))
    rr = label(panel(DR[k]), "RAFT-Stereo, as is (no hold)"); ff2 = label(panel(DF[k]), "Fast-FoundationStereo, as is (no hold)")
    top = np.hstack([lp, rr, held_panel(DR, k)]); bot = np.hstack([strip(k), ff2, held_panel(DF, k)])
    # rename titles of held panels with model name
    cv2.putText(top, "RAFT", (2 * PW + PW - 60, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA); cv2.putText(bot, "FFS", (2 * PW + PW - 50, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    fr_ = np.vstack([top, bot, bar]); ffp.stdin.write(fr_.tobytes())
    if png and bl[k] and sum(bl[max(0, k - 2):k + 1]) >= 2 and not os.path.exists(png): cv2.imwrite(png, fr_)
ffp.stdin.close(); ffp.wait(); print("wrote", out, N, "frames at", fps, "fps", os.path.getsize(out) // 1024, "KB")
