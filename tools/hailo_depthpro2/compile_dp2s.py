#!/usr/bin/env python3
"""Depth Pro 2 S ONNX -> Hailo-8 HEF.  NOT RUN YET (the PC with the Dataflow Compiler was unreachable when this was written).
Run on the x86 PC inside the DFC 3.34 environment, from a folder holding the .onnx and calib_*.npz of one size:
    python3 compile_dp2s.py 256x192 [--alls=extra_lines.txt] [--parse-only]
Steps: parse, int8 quantise, compare the quantised emulator with the float ONNX, compile.  Stops at the first step that fails."""
import sys, numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

size = sys.argv[1]; name = f"depthpro2s_{size}"
extra = next((open(a.split("=", 1)[1]).read() for a in sys.argv if a.startswith("--alls=")), "")   # e.g. quantization_param({conv*}, precision_mode=a16_w16)
r = ClientRunner(hw_arch="hailo8")
r.translate_onnx_model(f"{name}.onnx", name); r.save_har(f"{name}.har"); print("PARSED", name, flush=True)
if "--parse-only" in sys.argv: sys.exit()
imgs = np.load(f"calib_{size}.npz")["images"].astype(np.float32)
# the chip takes plain uint8 RGB; ImageNet normalisation is done on it
r.load_model_script("input_normalization = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])\n"
                    "model_optimization_flavor(optimization_level=1, compression_level=0)\n"
                    "model_optimization_config(checker_cfg, policy=disabled)\n" + extra + "\n")     # the built-in layer analysis ran a 14 GB PC out of memory
r.optimize(imgs); r.save_har(f"{name}_q.har"); print("QUANTISED", flush=True)

import onnxruntime
ort = onnxruntime.InferenceSession(f"{name}.onnx", providers=["CPUExecutionProvider"])
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
test = imgs[::max(1, len(imgs) // 16)][:16]
with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    q = np.asarray(r.infer(ctx, test)).reshape(len(test), *imgs.shape[1:3])
errs = []
for im, b in zip(test, q):
    a = ort.run(None, {"image": ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    m = a > 0.08                                   # inverse depth above ~0.08 = nearer than about 10 m for our camera
    if m.any(): errs.append(float(np.median(np.abs(b[m] - a[m]) / a[m])))
print(f"int8 emulator vs float, pictures nearer than 10 m: median relative difference {np.median(errs) * 100:.1f}% (worst picture {max(errs) * 100:.1f}%)", flush=True)
open(f"{name}.hef", "wb").write(r.compile()); print("COMPILED", f"{name}.hef")
