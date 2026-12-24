#!/usr/bin/env python3
"""SmoothQuant-style rescaling of every transformer block in the Depth Pro 2 S ONNX. The model's output does not change;
only the sizes of the numbers passed between layers move into the weights, per channel:
  LayerNorm -> q,k,v    and    LayerNorm -> fc1      (LayerNorm gain and bias / s, weight rows * s)
  v -> attention -> proj                             (v weight columns / t, proj weight rows * t)
  q against k                                        (q / u, k * u; channels rotated together by RoPE share one u)
usage: smooth_dp2s.py <alpha> <in.onnx> <out.onnx> <calib.npz>"""
import sys, numpy as np, onnx, onnxruntime
from onnx import numpy_helper, helper
alpha, src, dst, calib = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
m = onnx.load(src); g = m.graph
init = {t.name: t for t in g.initializer}; nodes = {n.name: n for n in g.node}; prod = {o: n for n in g.node for o in n.output}
MEAN = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)
imgs = np.load(calib)["images"].astype(np.float32)


def constant(name):
    while name not in init:
        n = prod[name]
        if n.op_type == "Constant": return numpy_helper.to_array(n.attribute[0].t)
        assert n.op_type == "Identity", n.op_type
        name = n.input[0]
    return numpy_helper.to_array(init[name])


def own(node, pos):
    """A private copy of a node's weight (the exporter shares equal tensors between layers), so it can be changed."""
    new = f"{node.name}:w{pos}"
    if node.input[pos] != new:
        t = numpy_helper.from_array(constant(node.input[pos]).astype(np.float32).copy(), new); g.initializer.append(t); init[new] = g.initializer[-1]; node.input[pos] = new
    return numpy_helper.to_array(init[new]).copy()


def put(node, pos, a):
    init[node.input[pos]].CopyFrom(numpy_helper.from_array(a.astype(np.float32), node.input[pos]))


B = [{k: nodes[f"/blocks.{i}/{p}"] for k, p in (("n1", "n1/LayerNormalization"), ("n2", "n2/LayerNormalization"), ("q", "q/MatMul"), ("k", "k/MatMul"),
     ("v", "v/MatMul"), ("turn", "turn/MatMul"), ("proj", "proj/MatMul"), ("fc1", "mlp/fc1/MatMul"))} for i in range(12)]


def amax(tensors):
    """Largest absolute value per channel (last axis) of each tensor over the calibration pictures."""
    e = onnx.ModelProto(); e.CopyFrom(m)
    e.graph.output.extend([helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None) for t in tensors])
    s = onnxruntime.InferenceSession(e.SerializeToString(), providers=["CPUExecutionProvider"]); out = {}
    for im in imgs[::8]:
        r = s.run(tensors, {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)})
        for t, a in zip(tensors, r):
            v = np.abs(a).reshape(-1, a.shape[-1]).max(0); out[t] = np.maximum(out.get(t, 0), v)
    return out


def factor(a, w):
    s = np.maximum(a, 1e-5) ** alpha / np.maximum(w, 1e-5) ** (1 - alpha)
    return s / np.exp(np.log(s).mean())                       # keep the overall size, only move it between channels


stats = amax([b[k].output[0] for b in B for k in ("n1", "n2", "q", "k", "v")])
spread = lambda a: a.max() / np.median(a)
before = {k: np.median([spread(stats[b[k].output[0]]) for b in B]) for k in ("n1", "n2", "q", "k", "v")}
for b in B:
    # q against k: union the channels the rotation mixes, one factor per group
    T = constant(b["turn"].input[1]); parent = list(range(T.shape[0]))
    def root(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.abs(T) > 0.5)): parent[root(int(i))] = root(int(j))
    groups = {}
    for i in range(T.shape[0]): groups.setdefault(root(i), []).append(i)
    aq, ak = stats[b["q"].output[0]], stats[b["k"].output[0]]; u = np.ones(T.shape[0])
    for c in groups.values(): u[c] = np.sqrt(max(aq[c].max(), 1e-5) / max(ak[c].max(), 1e-5))
    put(b["q"], 1, own(b["q"], 1) / u[None]); put(b["k"], 1, own(b["k"], 1) * u[None])
    # v -> proj
    Wp = own(b["proj"], 1); t = factor(stats[b["v"].output[0]], np.abs(Wp).max(1))
    put(b["v"], 1, own(b["v"], 1) / t[None]); put(b["proj"], 1, Wp * t[:, None])
    # LayerNorm -> q,k,v
    W = [own(b[k], 1) for k in ("q", "k", "v")]; s = factor(stats[b["n1"].output[0]], np.max([np.abs(w).max(1) for w in W], axis=0))
    put(b["n1"], 1, own(b["n1"], 1) / s); put(b["n1"], 2, own(b["n1"], 2) / s)
    for k, w in zip(("q", "k", "v"), W): put(b[k], 1, w * s[:, None])
    # LayerNorm -> fc1
    Wf = own(b["fc1"], 1); s = factor(stats[b["n2"].output[0]], np.abs(Wf).max(1))
    put(b["n2"], 1, own(b["n2"], 1) / s); put(b["n2"], 2, own(b["n2"], 2) / s); put(b["fc1"], 1, Wf * s[:, None])
onnx.save(m, dst)
stats = amax([b[k].output[0] for b in B for k in ("n1", "n2", "q", "k", "v")])
for k, name in (("n1", "into attention"), ("n2", "into the MLP"), ("q", "q"), ("k", "k"), ("v", "v")):
    print(f"SPREAD {name:15s} largest channel / typical channel: {before[k]:7.1f} -> {np.median([spread(stats[b[k].output[0]]) for b in B]):6.1f}")
A = onnxruntime.InferenceSession(src, providers=["CPUExecutionProvider"]); C = onnxruntime.InferenceSession(dst, providers=["CPUExecutionProvider"]); worst = 0
for im in imgs[5::32]:
    x = {"image": ((im - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)}
    a, c = A.run(None, x)[0], C.run(None, x)[0]; k = a > 0.08; worst = max(worst, float(np.median(np.abs(c[k] - a[k]) / a[k])))
print(f"UNCHANGED check: worst picture median diff {100 * worst:.3f}%  alpha {alpha} -> {dst}")
