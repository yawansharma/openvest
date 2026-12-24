"""One quantisation setting: parse (once), quantise, score against the float ONNX.  usage: sweep.py <name> <alls file> <level>"""
import sys, os, numpy as np, onnxruntime
from hailo_sdk_client import ClientRunner, InferenceContext
name, alls, level = sys.argv[1], sys.argv[2], sys.argv[3]; net = "depthpro2s_256x192"
import os; r = ClientRunner(har=name + "_in.har" if os.path.exists(name + "_in.har") else net + ".har")
imgs = np.load("calib_256x192.npz")["images"].astype(np.float32)
r.load_model_script("input_normalization = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])\n"
                    "model_optimization_flavor(optimization_level=%s, compression_level=0)\n" % level +
                    "model_optimization_config(checker_cfg, policy=disabled)\n" + open(alls).read() + "\n")
r.optimize(imgs); r.save_har(name + "_q.har"); print("QUANTISED", flush=True)
mean = np.array([123.675, 116.28, 103.53], np.float32); std = np.array([58.395, 57.12, 57.375], np.float32)
test = imgs[5::32]
ort = onnxruntime.InferenceSession(net + ".onnx", providers=["CPUExecutionProvider"])
with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx: q = np.asarray(r.infer(ctx, test)).reshape(len(test), 192, 256)
errs, cor = [], []
for im, b in zip(test, q):
    a = ort.run(None, {"image": ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    m = a > 0.08; errs.append(float(np.median(np.abs(b[m] - a[m]) / a[m]))); cor.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
print("RESULT %s level %s: median diff %.1f%% (worst picture %.1f%%) correlation %.3f" % (name, level, 100 * np.median(errs), 100 * max(errs), np.median(cor)), flush=True)
