#!/usr/bin/env python3
"""Run a compiled Depth Pro 2 on the real Hailo-8 and compare it with the full-precision model (and Hailo's emulator).
  ref <model.onnx> <holdout.npz> <ref.npy>                 full-precision outputs, once (CPU, no chip needed)
  chip <model.hef> <holdout.npz> <ref.npy> [emulator.npy]  needs the chip free: nothing else may hold it"""
import sys, time, numpy as np
imgs = np.load(sys.argv[3])["images"]
if sys.argv[1] == "ref":
    import onnxruntime
    mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
    s = onnxruntime.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
    out = np.stack([s.run(None, {s.get_inputs()[0].name: ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0] for im in imgs.astype(np.float32)])
    np.save(sys.argv[4], out); print("reference", out.shape); sys.exit()
from hailo_platform import HEF, VDevice, ConfigureParams, HailoStreamInterface, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType
ref = np.load(sys.argv[4]); hef = HEF(sys.argv[2])
with VDevice() as dev:
    ng = dev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
    ip = InputVStreamParams.make(ng, format_type=FormatType.UINT8); op = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
    n_in = hef.get_input_vstream_infos()[0].name
    with ng.activate(ng.create_params()), InferVStreams(ng, ip, op) as pipe:
        pipe.infer({n_in: imgs[:1]}); t = time.time(); out = list(pipe.infer({n_in: imgs}).values())[0]; fps = len(imgs) / (time.time() - t)
        lat = []
        for im in imgs[:20]: t = time.time(); pipe.infer({n_in: im[None]}); lat.append(time.time() - t)
out = np.asarray(out).reshape(ref.shape); np.save(sys.argv[2] + ".out.npy", out)
def score(tag, a, b):
    e = np.array([np.median(np.abs(q[p > .08] - p[p > .08]) / p[p > .08]) for p, q in zip(a, b)])
    c = a > (537 / 656) / 1.5; near = a[c] / np.maximum(b[c], 1e-4)
    print(f"{tag}: typical {100*np.median(e):.1f}%  90th percentile {100*np.percentile(e,90):.1f}%  worst {100*e.max():.1f}%  under 1.5 m reads {np.median(near):.2f}x, {100*(near>1.25).mean():.0f}% over a quarter too far")
print(f"speed {fps:.1f} frames/s, one frame {1000*np.median(lat):.0f} ms")
score("chip vs full precision", ref, out)
if len(sys.argv) > 5:
    em = np.load(sys.argv[5]).reshape(ref.shape); score("emulator vs full precision", ref, em); score("chip vs emulator", em, out)
