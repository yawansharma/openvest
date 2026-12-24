#!/usr/bin/env python3
"""Score saved quantised models on pictures that were NOT used to set the number scales.
  make <out.npz>                       (Pi) 48 rectified left frames that are not in the calibration set
  score <name> <ref.onnx> <holdout>    (machine with Hailo's compiler) <name>_q.har against the full-precision model"""
import os, sys, glob, numpy as np
if sys.argv[1] == "make":
    import cv2
    ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT)
    from nav.depth import StereoDepth
    sd = StereoDepth(rows=(0.12, 1.0)); files = sorted(glob.glob(ROOT + "/captures/walks/*/left/*.jpg"))
    used = {im.tobytes() for im in np.load(ROOT + "/models/depthpro2/calib_256x192.npz")["images"]}; out = []
    for i in np.linspace(0, len(files) - 1, 48 * 2 + 1).astype(int)[1::2]:
        for j in (i + 5, i + 9, i - 5):
            f = files[int(np.clip(j, 0, len(files) - 1))]; L = cv2.imread(f); R = cv2.imread(f.replace("/left/", "/right/"))
            if L is None or R is None: continue
            L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
            x = cv2.cvtColor(cv2.resize(sd.rectify(L, R)[0], (256, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            if x.tobytes() not in used: out.append(x); break
    np.savez(sys.argv[2], images=np.stack(out)); print("holdout pictures:", len(out))
else:
    import onnxruntime
    from hailo_sdk_client import ClientRunner, InferenceContext
    name, ref, hold = sys.argv[2], sys.argv[3], sys.argv[4]
    imgs = np.load(hold)["images"].astype(np.float32); mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
    r = ClientRunner(har=name + "_q.har")
    with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx: q = np.asarray(r.infer(ctx, imgs, batch_size=4)).reshape(len(imgs), 192, 256)
    ort = onnxruntime.InferenceSession(ref, providers=["CPUExecutionProvider"]); e = []; near = []
    for im, b in zip(imgs, q):
        a = ort.run(None, {"image": ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]; m = a > 0.08
        e.append(float(np.median(np.abs(b[m] - a[m]) / a[m])))
        c = a > (537.0 / 656.0) / 1.5; near.append(a[c] / np.maximum(b[c], 1e-4))   # how many times farther the quantised model reads what the original puts under 1.5 m
    e = np.array(e); near = np.concatenate(near)
    print(f"NEAR {name}: under 1.5 m reads {np.median(near):.2f}x, {100 * (near > 1.25).mean():.0f}% more than a quarter too far", flush=True)
    print(f"HOLDOUT {name}: typical {100 * np.median(e):.1f}%  90th percentile {100 * np.percentile(e, 90):.1f}%  worst {100 * e.max():.1f}%  pictures over 20%: {(e > 0.2).sum()} of {len(e)}", flush=True)
