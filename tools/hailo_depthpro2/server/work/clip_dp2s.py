#!/usr/bin/env python3
"""Cap the running total (the residual stream) of every transformer block at +-T and report how far the full-precision output moves.
usage: clip_dp2s.py <in.onnx> <calib.npz> <T> [<T> ...]   writes clip<T>.onnx"""
import sys, numpy as np, onnx, onnxruntime
from onnx import numpy_helper, helper
src, calib, Ts = sys.argv[1], sys.argv[2], [float(a) for a in sys.argv[3:]]
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
test = np.load(calib)["images"].astype(np.float32)[5::32]; X = lambda im: {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)}
sess = lambda m: onnxruntime.InferenceSession(m if isinstance(m, str) else m.SerializeToString(), providers=["CPUExecutionProvider"])
A = sess(src); REF = [A.run(None, X(im))[0] for im in test]
for T in Ts:
    m = onnx.load(src); g = m.graph; names = {f"/blocks.{i}/Add_{j}" for i in range(12) for j in (2, 3)}; new = []
    g.initializer.extend([numpy_helper.from_array(np.array(-T, np.float32), "clip_lo"), numpy_helper.from_array(np.array(T, np.float32), "clip_hi")])
    for n in g.node:
        new.append(n)
        if n.name in names:
            out = n.output[0]; n.output[0] = out + "_raw"; new.append(helper.make_node("Clip", [out + "_raw", "clip_lo", "clip_hi"], [out], name=n.name + "/Clip"))
    assert len(new) == len(g.node) + 24, "residual additions not found"
    del g.node[:]; g.node.extend(new); onnx.save(m, f"clip{int(T)}.onnx"); B = sess(m); e = []
    for im, a in zip(test, REF):
        b = B.run(None, X(im))[0]; k = a > 0.08; e.append(float(np.median(np.abs(b[k] - a[k]) / a[k])))
    print(f"CAP {T:6.0f}: full-precision output moves {100 * np.median(e):5.1f}% (worst picture {100 * max(e):5.1f}%)", flush=True)
