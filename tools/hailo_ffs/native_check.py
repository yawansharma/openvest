"""Does the parsed Hailo graph compute the same numbers as the ONNX it came from (float, no int8)?  usage (dfc venv): native_check.py <model.onnx> <name:shape,...>  (NCHW shapes; random input)"""
import sys, numpy as np, onnxruntime as ort
from hailo_sdk_client import ClientRunner, InferenceContext
p = sys.argv[1]; ins = {a.split(":")[0]: [int(x) for x in a.split(":")[1].split(",")] for a in sys.argv[2].split(";")}
rng = np.random.default_rng(1); X = {k: (rng.standard_normal(v) * (60 if k in ("image", "left", "right") else 1)).astype(np.float32) for k, v in ins.items()}
if "image" in X: X["image"] = (rng.random(ins["image"]) * 255).astype(np.float32)
ref = ort.InferenceSession(p).run(None, X)
r = ClientRunner(hw_arch="hailo8"); r.translate_onnx_model(p, "m", net_input_shapes=ins)
hin = [np.transpose(X[k], (0, 2, 3, 1)) for k in ins]
with r.infer_context(InferenceContext.SDK_NATIVE) as ctx: o = r.infer(ctx, hin if len(hin) > 1 else hin[0])
o = o if isinstance(o, (list, tuple)) else [o]
for i, (a, b) in enumerate(zip(ref, o)):
    b = np.transpose(b, (0, 3, 1, 2)) if b.ndim == 4 else b
    print(f"output {i}: shape onnx {a.shape} hailo {b.shape}  max|diff| {np.abs(a - b).max():.2e}  (values ~{np.abs(a).mean():.2f})")
