#!/usr/bin/env python3
"""Which layers of a quantised model cause the error?  Hailo's emulator, with chosen groups of layers switched to full precision.
Only valid for a model made WITHOUT bias correction (that step changes the weights, so "full precision" would no longer be the original model).
usage (machine with Hailo's compiler): layer_blame.py <name> <holdout.npz> <ref.npy> <shard> <shards>
Every process first checks itself: all layers full precision must match the original (< 1 %), or it stops."""
import sys, re, time, numpy as np, tensorflow as tf
name, hold, refp, sh, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
tf.config.threading.set_intra_op_parallelism_threads(12); tf.config.threading.set_inter_op_parallelism_threads(2)
from hailo_sdk_client import ClientRunner, InferenceContext
K = 537 / 656; imgs = np.load(hold)["images"].astype(np.float32); ref = np.load(refp).reshape(-1, 192, 256).astype(float)
pick = np.r_[1:48:3]; imgs, ref = imgs[pick], ref[pick]            # 16 pictures spread over the walks
def nums(b):
    e, s, r = [], [], []
    for p, q in zip(ref, b):
        m = p > .08; k = np.median(p[m] / np.maximum(q[m], 1e-4)); e.append(np.median(abs(q[m] - p[m]) / p[m])); s.append(np.median(abs(q[m] * k - p[m]) / p[m])); r.append(abs(np.log(k)))
    c = ref > K / 1.5
    return 100*np.median(e), 100*np.mean(e), 100*max(e), 100*(np.exp(np.mean(r))-1), 100*np.mean(s), np.median(ref[c] / np.maximum(b[c], 1e-4))
fmt = lambda v: "typical %5.1f%% mean %5.1f%% worst %5.1f%% | scale off %5.1f%% | shape %5.1f%% | near %.2fx" % v
r = ClientRunner(har=name + "_q.har"); ds = tf.data.Dataset.from_tensor_slices((imgs, np.zeros(len(imgs), np.float32)))
with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    m = r.get_keras_model(ctx); hm = m._model; L = hm.layers
    order = [l for l in hm.flow.toposort() if hasattr(L[l], "fully_native")]; short = {l: l.split("/")[-1] for l in order}
    def run(native):
        native = set(native)
        for l in order: L[l].fully_native = l in native
        x = m.run(ds, 4, len(imgs)); return np.asarray(x[0] if isinstance(x, (list, tuple)) else x).reshape(-1, 192, 256)
    m.run(ds.take(1), 1, 1); v = nums(run(order)); print("CHECK all full precision | " + fmt(v), flush=True)
    if not v[2] < 1: print("STOPPED: control failed", flush=True); sys.exit(1)
    if sh == 0: print("ORDER", " ".join(short[l] for l in order), flush=True); print("CHECK all quantised | " + fmt(nums(run([]))), flush=True)
    typ = {}
    for l in order: typ.setdefault(re.sub(r"\d+", "", short[l]).strip("_"), []).append(l)
    n = 24; seg = [order[len(order) * i // n:len(order) * (i + 1) // n] for i in range(n)]
    jobs = []
    for i, s in enumerate(seg):
        nm = "%02d %s..%s" % (i, short[s[0]], short[s[-1]]); jobs += [("HURT seg " + nm, [l for l in order if l not in set(s)]), ("FIX seg " + nm, s)]
    jobs += [("FIX type %s (%d)" % (k, len(v)), v) for k, v in typ.items() if len(v) > 5]
    for j, (nm, ls) in enumerate(jobs):
        if j % ns != sh: continue
        t = time.time(); print("%s | %s | %ds" % (nm, fmt(nums(run(ls))), time.time() - t), flush=True)
print("FINISHED", flush=True)
