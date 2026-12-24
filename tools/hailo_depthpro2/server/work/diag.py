import numpy as np, onnxruntime, sys
from hailo_sdk_client import ClientRunner, InferenceContext
r = ClientRunner(har="uC/depthpro2s_256x192_q.har")
imgs = np.load("calib_256x192.npz")["images"].astype(np.float32)[::64]
mean = np.array([123.675,116.28,103.53],np.float32); std = np.array([58.395,57.12,57.375],np.float32)
ort = onnxruntime.InferenceSession("depthpro2s_256x192.onnx", providers=["CPUExecutionProvider"])
A = [ort.run(None, {"image": ((im-mean)/std).transpose(2,0,1)[None].astype(np.float32)})[0][0,0] for im in imgs]
for nm, c in (("float (Hailo, before rounding)", InferenceContext.SDK_FP_OPTIMIZED), ("8-bit (quantised)", InferenceContext.SDK_QUANTIZED)):
    with r.infer_context(c) as ctx: q = np.asarray(r.infer(ctx, imgs))
    print("RES", nm, "shape", q.shape)
    q = q.reshape(len(imgs), 192, 256)
    for a, b in zip(A, q):
        m = a > 0.08
        print("RES    orig median %.3f  here median %.3f   median rel diff %5.1f%%   correlation %.3f" % (np.median(a[m]), np.median(b[m]), 100*np.median(np.abs(b[m]-a[m])/a[m]), np.corrcoef(a.ravel(), b.ravel())[0,1]))
