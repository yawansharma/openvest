#!/usr/bin/env python3
"""Put the rescaled weights of smooth_dp2s.py (made on the unsplit model) into the split-stream model, whose layers carry other names:
weights are matched by their exact values.  usage: transplant.py <orig.onnx> <smoothed.onnx> <split.onnx> <out.onnx> <calib.npz>"""
import sys, numpy as np, onnx, onnxruntime
from onnx import numpy_helper
orig, smooth, split, out, calib = sys.argv[1:6]


def resolver(m):
    init = {t.name: t for t in m.graph.initializer}; prod = {o: n for n in m.graph.node for o in n.output}
    def get(name):
        while name not in init:
            n = prod.get(name)
            if n is None: return None
            if n.op_type == "Constant": return numpy_helper.to_array(n.attribute[0].t)
            if n.op_type != "Identity": return None
            name = n.input[0]
        return numpy_helper.to_array(init[name])
    return get


A, B, S = onnx.load(orig), onnx.load(smooth), onnx.load(split); a, b, s = resolver(A), resolver(B), resolver(S)
key = lambda w: (w.shape, w.tobytes())
table, by_name = {}, {n.name: n for n in B.graph.node}
for n in A.graph.node:
    if n.op_type not in ("MatMul", "LayerNormalization"): continue
    for x, y in zip(n.input, by_name[n.name].input):
        w, v = a(x), b(y)
        if w is not None and v is not None and w.ndim and not np.array_equal(w, v): table[key(w)] = v
used, count = set(), 0
for n in S.graph.node:
    if n.op_type not in ("MatMul", "LayerNormalization"): continue
    for pos, name in enumerate(n.input):
        w = s(name)
        if w is None or w.ndim == 0 or key(w) not in table: continue
        new = f"{n.name}:s{pos}"; S.graph.initializer.append(numpy_helper.from_array(table[key(w)].astype(np.float32), new)); n.input[pos] = new
        used.add(key(w)); count += 1
print(f"TRANSPLANT {len(used)} of {len(table)} rescaled weights found, placed {count} times")
assert len(used) == len(table), "some rescaled weights have no match"
onnx.save(S, out)
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
P = lambda p: onnxruntime.InferenceSession(p, providers=["CPUExecutionProvider"]); X, Y = P(orig), P(out); worst = 0
for im in np.load(calib)["images"].astype(np.float32)[5::32]:
    f = {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)}
    u, v = X.run(None, f)[0], Y.run(None, f)[0]; k = u > 0.08; worst = max(worst, float(np.median(np.abs(v[k] - u[k]) / u[k])))
print(f"UNCHANGED check: worst picture median diff {100 * worst:.4f}% -> {out}")
