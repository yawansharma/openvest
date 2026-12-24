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
    bad = np.flatnonzero(e0 > 50)[:12]; print("collapsed", tag[bad].tolist(), flush=True)
    def test(nm, ls): e = run(set(ls), bad)[bad]; print(f"FIX {nm} | still collapsed {(e > 50).sum()}/{len(bad)} median {np.median(e):.0f}% each {e.round(0).astype(int).tolist()} | {round(time.time() - t0)}s", flush=True)
    pos = {sh[l]: k for k, l in enumerate(order)}; C = [pos[f"concat{b}"] for b in range(1, 13)] + [pos["ew_add67"] + 1]; cons = [l for l in order if sh[l].startswith("const_input")]
    blk = lambda a, b: order[C[a]:C[b + 1]]; att = [l for l in blk(0, 0) if pos[sh[l]] <= pos["conv5"]]; core = [l for l in att if pos[sh[l]] >= pos["linear_matmul1"]]; qk = [l for l in att if l not in core]
    T = [("block 0", blk(0, 0)), ("blocks 0-3", blk(0, 3)), ("before block 0", [l for l in order[:C[0]] if l not in cons]), ("block 0, softmax and products", core), ("block 0, q k v and rotary", qk), ("block 0, rest", [l for l in blk(0, 0) if l not in att]),
         ("block 1", blk(1, 1)), ("blocks 4-7", blk(4, 7)), ("blocks 8-11", blk(8, 11)), ("decoder", order[C[12]:]), ("blocks 2-3", blk(2, 3)), ("blocks 1-11 and decoder", order[C[1]:])]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    for k, (nm, ls) in enumerate(T):
        if k % b == a: test(nm, ls)
print("FINISHED", flush=True)
