import numpy as np, onnx, onnxruntime
from onnx import helper
m = onnx.load("depthpro2s_256x192.onnx")
T = [f"/blocks.{i}/{n}" for i in range(12) for n in ("Add_2", "Add_3")]
names = {n.name: n.output[0] for n in m.graph.node}
m.graph.output.extend([helper.make_tensor_value_info(names[t + "/Add"] if t + "/Add" in names else names[t], onnx.TensorProto.FLOAT, None) for t in T])
outs = [names[t + "/Add"] if t + "/Add" in names else names[t] for t in T]
s = onnxruntime.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
im = np.load("calib_256x192.npz")["images"].astype(np.float32)[5::32][:3]
mean = np.array([123.675,116.28,103.53],np.float32); std = np.array([58.395,57.12,57.375],np.float32)
R = [s.run(outs, {"image": ((x-mean)/std).transpose(2,0,1)[None].astype(np.float32)}) for x in im]
for k, t in enumerate(T):
    a = np.abs(np.stack([r[k].reshape(-1, r[k].shape[-1])[5:] for r in R]))   # picture, token, channel
    big = a.max(); p99 = np.percentile(a, 99); tok = np.unique(np.where(a > big / 2)[1]); ch = np.unique(np.where(a > big / 2)[2])
    print(f"OUT {t:18s} largest {big:8.1f}  99% are under {p99:6.1f}  tokens with huge values {tok[:8].tolist()} (of {a.shape[1]})  channels {ch[:6].tolist()}")
