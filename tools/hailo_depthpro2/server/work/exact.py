"""Which Hailo simulator matches the real chip?  exact.py <har> <CONTEXT> <holdout.npz> <chip.npy> <emu.npy> [all]"""
import sys, time, numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
har, cx, hold, chip, emu = sys.argv[1:6]; pick = np.arange(48) if len(sys.argv) > 6 else np.array([0, 5, 8, 16, 19, 30, 31, 34, 39, 43, 45, 47])
im = np.load(hold)["images"].astype(np.float32)[pick]; C = np.load(chip).reshape(48, 192, 256)[pick]; E = np.load(emu).reshape(48, 192, 256)[pick]
t = time.time(); r = ClientRunner(har=har)
with r.infer_context(getattr(InferenceContext, cx)) as c: q = np.asarray(r.infer(c, im, batch_size=4)).reshape(len(im), 192, 256)
d = lambda a, b: 100 * np.array([np.median(np.abs(y - x) / np.maximum(x, .08)) for x, y in zip(a, b)])
for n, o in (("chip", C), ("old simulator output", E)): e = d(o, q); print(f"MATCH {har} {cx} vs {n}: typical {np.median(e):.2f}% worst {e.max():.2f}%  identical pixels {100*np.mean(np.abs(o-q)<3e-5):.1f}%  ({time.time()-t:.0f}s)", flush=True)
np.save("exact_%s_%s.npy" % (har.split("/")[-1][:-4], cx), q)
