# Hailo's emulator on the frames where the chip collapses
import sys, numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
n = sys.argv[1]; z = np.load("collapse.npz"); x = z["images"].astype(np.float32); ref = z["ref"].astype(np.float32); r = ClientRunner(har=n + "_q.har")
for mode in ("SDK_QUANTIZED", "SDK_BIT_EXACT") if len(sys.argv) > 2 else ("SDK_QUANTIZED",):
    try:
        with r.infer_context(getattr(InferenceContext, mode)) as c: q = np.asarray(r.infer(c, x, batch_size=1)).reshape(len(x), 192, 256)
        np.save(f"collapse_{n}_{mode}.npy", q)
        print("EMU", n, mode, {t: round(float(100 * np.median(np.abs(b[a > .08] / a[a > .08] - 1))), 1) for t, a, b in zip(z["tag"], ref, q)}, flush=True)
    except Exception as e: print("EMU", n, mode, "failed:", str(e)[:200], flush=True)
