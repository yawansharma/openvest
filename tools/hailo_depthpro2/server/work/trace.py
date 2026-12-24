"""Which layers make the picture collapse?  Hailo's emulator; one group of layers at a time in full precision; count the collapsed pictures."""
import sys, re, time, numpy as np, tensorflow as tf
from hailo_sdk_client import ClientRunner, InferenceContext
n = sys.argv[1]; z = np.load("trace.npz"); x = z["images"].astype(np.float32); ref = z["ref"].astype(np.float32); tag = z["tag"]
r = ClientRunner(har=n + "_q.har"); t0 = time.time()
err = lambda q: np.array([100 * np.median(np.abs(b[a > .08] / a[a > .08] - 1)) for a, b in zip(ref, q)])
with r.infer_context(InferenceContext.SDK_QUANTIZED) as c:
    m = r.get_keras_model(c); L = m._model.layers; order = [l for l in m._model.flow.toposort() if hasattr(L[l], "fully_native")]; sh = {l: l.split("/")[-1] for l in order}
    def run(native, idx=None):
        idx = np.arange(len(x)) if idx is None else idx
        for l in order: L[l].fully_native = l in native
        o = m.run(tf.data.Dataset.from_tensor_slices((x[idx], np.zeros(len(idx), np.float32))), 4, len(idx)); o = np.asarray(o[0] if isinstance(o, (list, tuple)) else o).reshape(-1, 192, 256)
        f = np.full(len(x), np.nan); f[idx] = [100 * np.median(np.abs(b[a > .08] / a[a > .08] - 1)) for a, b in zip(ref[idx], o)]; return f
    e0 = run(set()); print("ORDER", " ".join(sh[l] for l in order)); print("QUANTISED", dict(zip(tag.tolist(), e0.round(0).tolist())), flush=True)
    e1 = run(set(order)); print("ALL FULL", dict(zip(tag.tolist(), e1.round(0).tolist())), flush=True)
    bad = np.flatnonzero(e0 > 50)[:12]; print("collapsed", tag[bad].tolist(), flush=True)
    def test(nm, ls): e = run(set(ls), bad)[bad]; print(f"FIX {nm} | still collapsed {(e > 50).sum()}/{len(bad)} median {np.median(e):.0f}% | {round(time.time() - t0)}s", flush=True); return (e > 50).sum(), np.median(e)
    k = 24; seg = [order[len(order) * i // k:len(order) * (i + 1) // k] for i in range(k)]; s = [(test(f"seg {i:02d} {sh[g[0]]}..{sh[g[-1]]}", g), i) for i, g in enumerate(seg)]
    for _, i in sorted(s)[:2]:
        s2 = [(test(f"  in seg {i:02d}: {sh[l]}", [l]), l) for l in seg[i]]
print("FINISHED", flush=True)
