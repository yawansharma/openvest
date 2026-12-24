#!/usr/bin/env python3
"""How well could the Pi's processor correct the chip's picture-wide scale?  It runs the ORIGINAL model (same network, full precision) now and then; its scale is used until the next one.
usage, three steps because onnxruntime and hailo_platform live in different Pythons:
  python3 scale_follow.py prep <walk folder> <first frame> <frames> <x.npz>
  /home/admin/dp2env/bin/python scale_follow.py ref <original.onnx> <x.npz> [threads]     writes x.npz.ref.npy
  python3 scale_follow.py chip <model.hef> <x.npz>                                       needs the chip free"""
import os, sys, time, glob, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); mode = sys.argv[1]
if mode == "prep":
    import cv2
    from nav.depth import StereoDepth
    walk, a, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); SD = StereoDepth(rows=(0.12, 1.0)); ims = []
    for f in sorted(glob.glob(walk + "/left/*.jpg"))[a:a + n]:
        L, R = cv2.imread(f), cv2.imread(f.replace("/left/", "/right/"))
        if L.shape[1] != SD.size[0]: L, R = cv2.resize(L, SD.size), cv2.resize(R, SD.size)
        ims.append(cv2.cvtColor(cv2.resize(SD.rectify(L, R)[0], (256, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    np.savez(sys.argv[5], images=np.stack(ims)); print(os.path.basename(walk), len(ims), "frames"); sys.exit()
if mode == "ref":
    import onnxruntime
    ims = np.load(sys.argv[3])["images"]; o = onnxruntime.SessionOptions(); o.intra_op_num_threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4; s = onnxruntime.InferenceSession(sys.argv[2], o, providers=["CPUExecutionProvider"]); nm = s.get_inputs()[0].name
    mean, std = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32); ref, t = [], []
    for im in ims: x = ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32); q = time.time(); ref.append(s.run(None, {nm: x})[0][0, 0]); t.append(time.time() - q)
    np.save(sys.argv[3] + ".ref.npy", np.stack(ref)); print(f"  original model on the processor: {1000 * np.median(t):.0f} ms with {o.intra_op_num_threads} threads"); sys.exit()
from hailo_platform import HEF, VDevice, ConfigureParams, HailoStreamInterface, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType
ims = np.load(sys.argv[3])["images"]; ref = np.load(sys.argv[3] + ".ref.npy"); hef = HEF(sys.argv[2])
with VDevice() as dev:
    ng = dev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]; k = hef.get_input_vstream_infos()[0].name
    with ng.activate(ng.create_params()), InferVStreams(ng, InputVStreamParams.make(ng, format_type=FormatType.UINT8), OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)) as p: out = np.asarray(list(p.infer({k: ims}).values())[0]).reshape(ref.shape)
sc = np.array([np.median(r[r > .08] / np.maximum(q[r > .08], 1e-3)) if (r > .08).sum() > 500 else 1.0 for r, q in zip(ref, out)])
def show(tag, b, i0=0):
    R, B = ref[i0:], b[i0:]; e = [np.median(np.abs(q[r > .08] - r[r > .08]) / r[r > .08]) for r, q in zip(R, B) if (r > .08).sum() > 500]; c = R > (537 / 656) / 1.5
    print(f"  {tag:32s} typical {100*np.median(e):4.1f}%  90th {100*np.percentile(e, 90):4.1f}%  worst {100*max(e):4.1f}%" + (f"  near {np.median(R[c] / np.maximum(B[c], 1e-4)):.2f}x" if c.sum() > 2000 else ""))
print("  scale needed:", " ".join(f"{v:.2f}" for v in sc[:24])); show("chip alone", out, 16)
for d in (0, 1, 2, 4, 8, 16): show(f"scale from {d} frames ago", out * np.array([sc[max(0, i - d)] for i in range(len(sc))])[:, None, None], 16)
