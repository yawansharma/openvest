"""Side-by-side depth video of one walk: left picture | RAFT | Fast-FoundationStereo, same colours as the comparison pages.  usage:
  walk_video.py <walk_dir> <raft.npz> <ffs.npz> <out.mp4> <title>   (both from walk_depth.py: raw per-frame disparity, no temporal filter) [--png=first_frame.png]
Colours: turbo, red = near, blue = far, 0.4 to 10 m (depth = f*B/disparity), grey = no distance (disparity outside 1..77 px).  Plays at the walk's real speed (frames are every Nth of the recording)."""
import os, sys, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
wd, fr, ff, out, title = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]; png = next((a[6:] for a in sys.argv if a.startswith("--png=")), None)
R = np.load(fr); Fq = np.load(ff); assert (R["ids"] == Fq["ids"]).all(); ids = [int(i) for i in R["ids"]]
F, B = 537.0, 0.06; FB = F * B; DMIN, DMAX = 0.4, 10.0; PW, PH = 480, 360
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0))
import json; meta = json.load(open(wd + "/meta.json")); fps_src = meta["frames_saved"] / max(meta["active_s"], 1e-3); stride = ids[1] - ids[0] if len(ids) > 1 else 1; fps = max(1.0, round(fps_src / stride, 2))
def colour(d):
    d = np.nan_to_num(d.astype(np.float32)); ok = (d > 1) & (d < 77); depth = np.where(ok, F * B / np.maximum(d, 1e-3), DMAX)
    t = np.clip((np.log(depth) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1); im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im
def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1); cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img
bar = np.zeros((26, 3 * PW, 3), np.uint8); grad = cv2.applyColorMap((255 * (1 - np.linspace(0, 1, 3 * PW - 20))).astype(np.uint8)[None].repeat(10, 0), cv2.COLORMAP_TURBO); bar[3:13, 10:-10] = grad
for m in (0.4, 0.5, 1, 2, 3, 5, 10):
    x = 10 + int((np.log(m) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)) * (3 * PW - 21)); cv2.putText(bar, f"{m:g} m", (min(x, 3 * PW - 50), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
cv2.putText(bar, "grey = no distance", (3 * PW // 2 - 55, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1, cv2.LINE_AA) if False else None
ff_ = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * PW}x{PH + 26}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for k, i in enumerate(ids):
    l, _ = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    pan = [label(cv2.resize(l, (PW, PH), interpolation=cv2.INTER_AREA), f"left camera  (frame {i})"), label(cv2.resize(colour(R["disp"][k]), (PW, PH), interpolation=cv2.INTER_NEAREST), "RAFT-Stereo (PC, float)"), label(cv2.resize(colour(Fq["disp"][k]), (PW, PH), interpolation=cv2.INTER_NEAREST), "Fast-FoundationStereo (PC)")]
    fr_ = np.vstack([np.hstack(pan), bar]); ff_.stdin.write(fr_.tobytes())
    if png and k == len(ids) // 3: cv2.imwrite(png, fr_)
ff_.stdin.close(); ff_.wait(); print("wrote", out, len(ids), "frames at", fps, "fps", os.path.getsize(out) // 1024, "KB")
