#!/usr/bin/env python3
"""Depth Pro 2 S (full precision, fixed-size ONNX) depth-map video of one recorded walk, in three steps:
  prep <walk> <dir>              (Pi) rectified left frames at 640x480 + times.json
  infer <dir> <onnx> <part> <n>  (any machine) camera | depth pictures for every n-th frame starting at <part>
  encode <dir> <out.mp4>         (Pi) video, each picture shown as long as the recording really took (pauses cut to 1 s)"""
import os, sys, json, subprocess, numpy as np, cv2
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FB = 537.0 / 656.0                                             # metres = (focal length / image width) / inverse depth, same at any input size


def prep(walk, out):
    sys.path.insert(0, ROOT)
    from nav.depth import StereoDepth
    from tools.replay import load
    sd = StereoDepth(rows=(0.12, 1.0)); d = f"{ROOT}/captures/walks/{walk}"; _, recs, _ = load(d); os.makedirs(out + "/in", exist_ok=True); times = []
    for r in recs:
        L = cv2.imread(f"{d}/left/{r['i']:06d}.jpg"); R = cv2.imread(f"{d}/right/{r['i']:06d}.jpg")
        if L is None or R is None: continue
        L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
        l, _ = sd.rectify(L, R); cv2.imwrite(f"{out}/in/{r['i']:06d}.jpg", cv2.resize(l, (640, 480), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); times.append((r["i"], r["ts"]))
    json.dump(times, open(out + "/times.json", "w")); print("prepared", len(times), "frames; focal/width", sd.f / sd.size[0])


def infer(d, onnx, part, n):
    import onnxruntime
    opt = onnxruntime.SessionOptions(); opt.intra_op_num_threads = 4
    prov = ["CPUExecutionProvider"]
    if os.environ.get("GPU") is not None:                   # GPU=<card>: on a shared card, take only what is needed
        prov = [("CUDAExecutionProvider", {"device_id": int(os.environ["GPU"]), "gpu_mem_limit": 1400 * 1024 * 1024, "arena_extend_strategy": "kSameAsRequested"})] + prov
    net = onnxruntime.InferenceSession(onnx, opt, providers=prov); print("running on", net.get_providers()[0], flush=True); os.makedirs(d + "/out", exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    bar = np.linspace(0, 1, 440)[None].repeat(14, 0); bar_c = cv2.applyColorMap(((1 - bar) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    for f in sorted(os.listdir(d + "/in"))[part::n]:
        im = cv2.imread(f"{d}/in/{f}"); x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - mean) / std
        inv = net.run(None, {"image": x.transpose(2, 0, 1)[None]})[0][0, 0]
        depth = FB / np.maximum(inv, 1e-4)
        v = ((np.log(10) - np.log(np.clip(depth, 0.4, 10))) / (np.log(10) - np.log(0.4)) * 255).astype(np.uint8)
        col = cv2.applyColorMap(v, cv2.COLORMAP_TURBO)
        row = np.hstack([im, col]); foot = np.zeros((44, 1280, 3), np.uint8)
        med = float(np.median(depth[288:456, 224:416]))       # lower centre of the picture: the path just ahead
        cv2.putText(foot, f"frame {int(f[:-4])}   path ahead (lower centre): {med:.2f} m", (10, 29), 0, 0.7, (200, 255, 200), 2, cv2.LINE_AA)
        foot[10:24, 800:1240] = bar_c; cv2.putText(foot, "0.4 m", (735, 23), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(foot, "10 m +", (1205, 40), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for text, at in (("camera (undistorted)", 10), ("Depth Pro 2 Small, full precision (not the Hailo version)", 650)):
            cv2.rectangle(row, (at - 6, 4), (at + 9 * len(text) + 14, 30), (0, 0, 0), -1); cv2.putText(row, text, (at, 23), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f"{d}/out/{f}", np.vstack([row, foot]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def encode(d, out):
    times = json.load(open(d + "/times.json"))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x524", "-r", "10", "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for k, (i, t) in enumerate(times):
        im = cv2.imread(f"{d}/out/{i:06d}.jpg")
        if im is None: continue
        dt = times[k + 1][1] - t if k + 1 < len(times) else 0.5
        for _ in range(max(1, int(round(min(max(dt, 0.1), 1.0) * 10)))): ff.stdin.write(im.tobytes())
    ff.stdin.close(); ff.wait(); print("wrote", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep": prep(a[1], a[2])
    elif a[0] == "infer": infer(a[1], a[2], int(a[3]), int(a[4]))
    else: encode(a[1], a[2])
