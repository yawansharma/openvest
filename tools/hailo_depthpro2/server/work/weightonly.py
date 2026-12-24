"""Round ONLY the weights to 8 bits (per output channel), keep everything else full precision: how far does the depth move?"""
import numpy as np, onnx, onnxruntime
from onnx import numpy_helper
m = onnx.load("depthpro2s_256x192.onnx"); init = {t.name: t for t in m.graph.initializer}
done, params = set(), 0
for n in m.graph.node:
    if n.op_type not in ("Conv", "ConvTranspose", "MatMul", "Gemm"): continue
    for pos, name in enumerate(n.input[:2]):
        if name not in init or name in done: continue
        w = numpy_helper.to_array(init[name]).copy()
        if w.ndim < 2: continue
        axis = {"Conv": 0, "ConvTranspose": 1, "MatMul": w.ndim - 1, "Gemm": 0 if any(a.name == "transB" and a.i for a in n.attribute) else 1}[n.op_type]
        other = tuple(i for i in range(w.ndim) if i != axis)
        s = np.maximum(np.abs(w).max(axis=other, keepdims=True), 1e-12) / 127
        init[name].CopyFrom(numpy_helper.from_array((np.round(w / s) * s).astype(w.dtype), name)); done.add(name); params += w.size
print("weights rounded: %d tensors, %.1f million values" % (len(done), params / 1e6))
imgs = np.load("calib_256x192.npz")["images"].astype(np.float32)[5::32]
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
A = onnxruntime.InferenceSession("depthpro2s_256x192.onnx", providers=["CPUExecutionProvider"])
B = onnxruntime.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
errs, cor = [], []
for im in imgs:
    x = {"image": ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)}
    a, b = A.run(None, x)[0][0, 0], B.run(None, x)[0][0, 0]; k = a > 0.08
    errs.append(float(np.median(np.abs(b[k] - a[k]) / a[k]))); cor.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
print("WEIGHTS-ONLY 8-bit: median diff %.1f%% (worst picture %.1f%%) correlation %.3f" % (100 * np.median(errs), 100 * max(errs), np.median(cor)))
