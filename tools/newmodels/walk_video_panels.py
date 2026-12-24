"""Side-by-side depth video of one walk: left picture | any number of depth maps, same colours/scale as walk_video.py and the comparison pages.
usage: walk_video_panels.py <walk_dir> <out.mp4> <title> <label=file.npz> [<label=file.npz> ...] [--png=first.png]
Each .npz comes from walk_depth.py (PC) or walk_depth_hailo.py (Pi): ids, disp (N,492,656) raw disparity.  All files must hold the same frame ids.
Colours: turbo, red = near, blue = far, 0.4-10 m log scale (depth = f*B/disparity), grey = no distance (disparity outside 1..77 px).  Plays at the walk's real speed."""
import os, sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
args = [a for a in sys.argv[1:] if not a.startswith("--png=")]; png = next((a[6:] for a in sys.argv if a.startswith("--png=")), None)
wd, out, title = args[0].rstrip("/"), args[1], args[2]; maps = [(a.split("=", 1)[0], np.load(a.split("=", 1)[1])) for a in args[3:]]
ids = [int(i) for i in maps[0][1]["ids"]]; assert all([int(i) for i in z["ids"]] == ids for _, z in maps), "frame ids differ between the depth files"
F, B = 537.0, 0.06; DMIN, DMAX = 0.4, 10.0; PW, PH = 480, 360; NP = 1 + len(maps)
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); meta = json.load(open(wd + "/meta.json"))
stride = ids[1] - ids[0] if len(ids) > 1 else 1; fps = max(1.0, round(meta["frames_saved"] / max(meta["active_s"], 1e-3) / stride, 2))
def colour(d):
    d = np.nan_to_num(d.astype(np.float32)); ok = (d > 1) & (d < 77); depth = np.where(ok, F * B / np.maximum(d, 1e-3), DMAX)
    t = np.clip((np.log(depth) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)), 0, 1); im = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8), cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im
def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1); cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img
W = NP * PW; bar = np.zeros((26, W, 3), np.uint8); bar[3:13, 10:-10] = cv2.applyColorMap((255 * (1 - np.linspace(0, 1, W - 20))).astype(np.uint8)[None].repeat(10, 0), cv2.COLORMAP_TURBO)
for m in (0.4, 0.5, 1, 2, 3, 5, 10):
    x = 10 + int((np.log(m) - np.log(DMIN)) / (np.log(DMAX) - np.log(DMIN)) * (W - 21)); cv2.putText(bar, f"{m:g} m", (min(x, W - 50), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
TH = 28; ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{PH + 26 + TH}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
head = np.zeros((TH, W, 3), np.uint8); cv2.putText(head, f"{title}   [{meta.get('scenario', '')}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
for k, i in enumerate(ids):
    l, _ = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    pan = [label(cv2.resize(l, (PW, PH), interpolation=cv2.INTER_AREA), f"left camera  (frame {i})")] + [label(cv2.resize(colour(z["disp"][k]), (PW, PH), interpolation=cv2.INTER_NEAREST), name) for name, z in maps]
    fr = np.vstack([head, np.hstack(pan), bar]); ff.stdin.write(fr.tobytes())
    if png and k == len(ids) // 2: cv2.imwrite(png, fr)
ff.stdin.close(); ff.wait(); print("wrote", out, len(ids), "frames at", fps, "fps", os.path.getsize(out) // 1024, "KB")
