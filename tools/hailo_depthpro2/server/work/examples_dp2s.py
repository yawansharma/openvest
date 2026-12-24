#!/usr/bin/env python3
"""Example frames of the quantised models next to the full-precision one.
  dump <name|ref> <holdout.npz> <out.npy>   (machine with Hailo's compiler) inverse depth of <name>_q.har, or of the float model for 'ref'
  draw <holdout.npz> <dir> <out.jpg>        (Pi) camera | full precision | before the split (u7) | split (p4): good, typical and bad pictures"""
import sys, numpy as np
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)

if sys.argv[1] == "dump":
    name, imgs, out = sys.argv[2], np.load(sys.argv[3])["images"].astype(np.float32), sys.argv[4]
    if name == "ref":
        import onnxruntime
        s = onnxruntime.InferenceSession("depthpro2s_256x192.onnx", providers=["CPUExecutionProvider"])
        r = np.stack([s.run(None, {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0] for im in imgs])
    else:
        from hailo_sdk_client import ClientRunner, InferenceContext
        c = ClientRunner(har=name + "_q.har")
        with c.infer_context(InferenceContext.SDK_QUANTIZED) as ctx: r = np.asarray(c.infer(ctx, imgs, batch_size=4)).reshape(len(imgs), 192, 256)
    np.save(out, r.astype(np.float32)); print("dumped", name, r.shape)
else:
    import cv2
    imgs = np.load(sys.argv[2])["images"]; d = sys.argv[3]
    R, A, B = (np.load(f"{d}/{n}.npy") for n in ("ref", "u7", "p4"))
    err = lambda Q, i: float(np.median(np.abs(Q[i] - R[i])[R[i] > 0.08] / R[i][R[i] > 0.08]))
    eb = np.array([err(B, i) for i in range(len(imgs))]); order = np.argsort(eb); n = len(order)
    pick = [("good", order[2]), ("good", order[n // 8]), ("typical", order[n // 2 - 1]), ("typical", order[n // 2 + 1]), ("bad", order[-3]), ("worst", order[-1])]

    def colour(inv):
        depth = (537.0 / 656.0) / np.maximum(inv, 1e-4)
        v = ((np.log(10) - np.log(np.clip(depth, 0.4, 10))) / (np.log(10) - np.log(0.4)) * 255).astype(np.uint8)
        return cv2.resize(cv2.applyColorMap(v, cv2.COLORMAP_TURBO), (384, 288))

    def label(im, text):
        cv2.rectangle(im, (0, 0), (int(9.2 * len(text)) + 14, 26), (0, 0, 0), -1); cv2.putText(im, text, (7, 18), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return im

    rows = []
    for kind, i in pick:
        cam = cv2.resize(cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR), (384, 288), interpolation=cv2.INTER_CUBIC)
        rows.append(np.hstack([label(cam, f"camera  ({kind} case)"), label(colour(R[i]), "original model, full precision"),
                               label(colour(A[i]), f"8-bit, before the split: {100 * err(A, i):.0f}% off"), label(colour(B[i]), f"8-bit, split model: {100 * eb[i]:.0f}% off")]))
        rows.append(np.zeros((6, 384 * 4, 3), np.uint8))
    bar = np.linspace(0, 1, 600)[None].repeat(16, 0); foot = np.zeros((40, 1536, 3), np.uint8)
    foot[12:28, 500:1100] = cv2.applyColorMap(((1 - bar) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.putText(foot, "near 0.4 m", (390, 26), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(foot, "far 10 m +", (1110, 26), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(sys.argv[4], np.vstack(rows + [foot]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("drawn", sys.argv[4])
