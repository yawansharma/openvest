#!/usr/bin/env python3
"""Stand-in for 8-bit hardware, in plain ONNX Runtime: weights rounded per channel, activations rounded per tensor. Much cruder than
Hailo's converter, but minutes instead of half an hour.  usage: sim8.py <model.onnx> <ref.onnx> <calib.npz> [layers]
  'layers' also rounds one activation at a time, to list the ones that hurt most."""
import sys, numpy as np, onnx, onnxruntime, multiprocessing as mp
from onnx import numpy_helper, helper
model, ref, calib = sys.argv[1], sys.argv[2], sys.argv[3]
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
imgs = np.load(calib)["images"].astype(np.float32); X = lambda im: {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)}
OPS = ("Conv", "ConvTranspose", "MatMul", "Mul", "Add", "Softmax", "LayerNormalization", "Relu", "Erf", "Div")


def session(m, threads=8):
    o = onnxruntime.SessionOptions(); o.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(m if isinstance(m, str) else m.SerializeToString(), o, providers=["CPUExecutionProvider"])


def load():
    m = onnx.load(model); g = m.graph; init = {t.name: t for t in g.initializer}; done = set()
    live = {i.name for i in g.input}; acts = []
    for n in g.node:
        if any(i in live for i in n.input):
            live.update(n.output)
            if n.op_type in OPS: acts.append((n.output[0], n.op_type, n.name))
        if n.op_type in ("Conv", "ConvTranspose", "MatMul"):
            name = n.input[1]
            if name in init and name not in done:
                w = numpy_helper.to_array(init[name]).copy(); axis = {"Conv": 0, "ConvTranspose": 1, "MatMul": w.ndim - 1}[n.op_type]
                if w.ndim >= 2:
                    s = np.maximum(np.abs(w).max(axis=tuple(i for i in range(w.ndim) if i != axis), keepdims=True), 1e-12) / 127
                    init[name].CopyFrom(numpy_helper.from_array((np.round(w / s) * s).astype(w.dtype), name)); done.add(name)
    return m, acts


def ranges(acts):
    m = onnx.load(model); m.graph.output.extend([helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None) for t, _, _ in acts])
    s = session(m, 40); lo, hi = {}, {}
    for im in imgs[::16]:
        for (t, _, _), a in zip(acts, s.run([t for t, _, _ in acts], X(im))):
            lo[t] = min(lo.get(t, 0.0), float(a.min())); hi[t] = max(hi.get(t, 0.0), float(a.max()))
    return lo, hi


def rounded(m, pick, lo, hi):
    q = onnx.ModelProto(); q.CopyFrom(m); g = q.graph; new = []
    for n in g.node:
        new.append(n); t = n.output[0]
        if t in pick:
            s = max(hi[t] - lo[t], 1e-8) / 255; z = int(np.clip(round(-lo[t] / s), 0, 255)); n.output[0] = t + "_fp"
            g.initializer.extend([numpy_helper.from_array(np.array(s, np.float32), t + "_s"), numpy_helper.from_array(np.array(z, np.uint8), t + "_z")])
            new += [helper.make_node("QuantizeLinear", [t + "_fp", t + "_s", t + "_z"], [t + "_q"]), helper.make_node("DequantizeLinear", [t + "_q", t + "_s", t + "_z"], [t])]
    del g.node[:]; g.node.extend(new); return q


def score(s, A, test):
    e = []
    for im, a in zip(test, A):
        b = s.run(None, X(im))[0]; k = a > 0.08; e.append(float(np.median(np.abs(b[k] - a[k]) / a[k])))
    return float(np.median(e)), float(max(e))


def one(job):
    t, kind, name = job
    return score(session(rounded(M, {t}, LO, HI), 6), REF[:3], TEST[:3])[0], kind, name


if __name__ == "__main__":
    M, acts = load(); LO, HI = ranges(acts); TEST = imgs[5::32]; R = session(ref, 40); REF = [R.run(None, X(im))[0] for im in TEST]
    for label, pick in (("every activation 8-bit", {t for t, _, _ in acts}), ("additions kept full", {t for t, k, _ in acts if k != "Add"}),
                        ("weights only", set())):
        med, worst = score(session(rounded(M, pick, LO, HI), 40), REF, TEST); print(f"SIM {model:22s} {label:24s} median {100 * med:5.1f}%  worst {100 * worst:5.1f}%", flush=True)
    if len(sys.argv) > 4:
        with mp.get_context("fork").Pool(10) as pool: res = sorted(pool.map(one, acts), reverse=True)
        for e, kind, name in res[:25]: print(f"LAYER {100 * e:5.1f}%  {kind:18s} {name}")
