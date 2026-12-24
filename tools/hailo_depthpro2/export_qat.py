#!/usr/bin/env python3
"""Retrained weights (qat.py's best.pt) -> the same ONNX graph p9 was compiled from.  They are already rescaled: do not run smooth_dp2s.py on the result.
usage: dp2env/bin/python export_qat.py <best.pt> <out.onnx> <holdout.npz> <ref_holdout.npy>"""
import os, sys, collections; os.environ["SPLIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, onnx, onnxruntime, export_dp2s as E
src, out, hold, refp = sys.argv[1:5]
m = E.HailoDP2S(E.load_reference(), 256, 192).eval(); sd = {k: v.float() for k, v in torch.load(src, map_location="cpu", weights_only=True).items()}
for n, l in m.named_modules():                      # rotated models carry an offset in the q, k, v weights that the original does not have
    if isinstance(l, torch.nn.Linear) and l.bias is None and n + ".bias" in sd: l.bias = torch.nn.Parameter(torch.zeros(l.out_features))
r = m.load_state_dict(sd, strict=False); assert not r.unexpected_keys and all(k.endswith((".cos", ".sin", ".keep")) for k in r.missing_keys), r
with torch.no_grad(): torch.onnx.export(m, torch.randn(1, 3, 192, 256), out, opset_version=17, dynamo=False, input_names=["image"], output_names=["inv_depth"])
g = onnx.load(out); onnx.checker.check_model(g); print("operators:", dict(collections.Counter(n.op_type for n in g.graph.node)))
z = np.load(hold); im = z["images"] if "images" in z else z[z.files[0]]; ref = np.load(refp); s = onnxruntime.InferenceSession(out, providers=["CPUExecutionProvider"]); e = []; d = 0
M, S = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
for i in range(0, len(im), 4):
    x = ((im[i].astype(np.float32) - M) / S).transpose(2, 0, 1)[None]; a = s.run(None, {"image": x})[0].squeeze(); t = ref[i].squeeze(); k = t > 0.08
    if i < 8:
        with torch.no_grad(): b = m(torch.from_numpy(x)).numpy().squeeze()
        d = max(d, float(np.abs(a - b).max() / b.max()))
    e.append(100 * np.median(np.abs(t[k] / np.maximum(a[k], 1e-3) - 1)))
print(f"ONNX vs PyTorch {d:.1e}; {len(e)} test pictures, no rounding: typical {np.median(e):.1f}% worst {max(e):.1f}% from the original model -> {out}")
