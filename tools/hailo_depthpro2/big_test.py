#!/usr/bin/env python3
"""A larger chip test: frames spread over the walks that make_train.py kept wholly out of training.  Errors are against the full-precision model, not true distance.
  python3 big_test.py prep <x.npz> [frames=400]
  /home/admin/dp2env/bin/python scale_follow.py ref <original.onnx> <x.npz>      writes x.npz.ref.npy
  python3 big_test.py chip <x.npz> <model.hef>...                                needs the chip free; writes <x>_<model>.npy
  python3 big_test.py show <x.npz> <name>...                                     the first name is the one the others are compared with"""
import os, sys, glob, time, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT); mode, X = sys.argv[1:3]; stem = X[:-4]
if mode == "prep":
    import make_train as T, multiprocessing as mp, cv2
    fs = sorted(glob.glob(ROOT + "/captures/walks/*/left/*.jpg")); w = [f.split("/")[-3] for f in fs]; val = sorted(set(w))[5::11][:5]; fs = [f for f, k in zip(fs, w) if k in val]
    pick = [fs[i] for i in np.unique(np.linspace(0, len(fs) - 1, int(sys.argv[3]) if len(sys.argv) > 3 else 400).astype(int))]
    with mp.Pool(3, T.init) as p: out = p.map(T.one, pick, chunksize=8)
    ok = [(b, f.split("/")[-3]) for b, f in zip(out, pick) if b]; names = np.array([k for _, k in ok])
    np.savez(X, images=np.stack([cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 1), (256, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for b, _ in ok]), walk=names)
    print(len(fs), "frames in these walks, used:", {k: int((names == k).sum()) for k in val}); sys.exit()
if mode == "chip":
    from hailo_platform import HEF, VDevice, ConfigureParams, HailoStreamInterface, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType
    ims = np.load(X)["images"]
    for h in sys.argv[3:]:
        hef = HEF(h); n = os.path.basename(h)[:-4]
        with VDevice() as dev:
            ng = dev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]; k = hef.get_input_vstream_infos()[0].name
            with ng.activate(ng.create_params()), InferVStreams(ng, InputVStreamParams.make(ng, format_type=FormatType.UINT8), OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)) as p:
                p.infer({k: ims[:1]}); t = time.time(); o = np.concatenate([np.asarray(list(p.infer({k: ims[i:i + 50]}).values())[0], np.float16).reshape(-1, 192, 256) for i in range(0, len(ims), 50)]); print(f"{n}: {len(ims) / (time.time() - t):.1f} frames/s", flush=True)
        np.save(f"{stem}_{n}.npy", o)
    sys.exit()
ref = np.load(X + ".ref.npy"); walk = np.load(X)["walk"]; C = (537 / 656) / 1.5; S = {}
im = np.load(X)["images"].astype(np.float32); keep = []                       # drop frames that repeat the last kept view (standing still), and the skip= range (vest being handled, not worn)
skip = next((range(*map(int, a[5:].split("-"))) for a in sys.argv if a.startswith("skip=")), ()); sys.argv = [a for a in sys.argv if not a.startswith("skip=")]
for i in range(len(im)):
    if i not in skip and (not keep or walk[i] != walk[keep[-1]] or np.abs(im[i] - im[keep[-1]]).mean() > 8): keep.append(i)
print(f"{len(keep)} different frames of {len(im)}"); ref, walk = ref[keep], walk[keep]
for n in sys.argv[3:]:
    b = np.load(f"{stem}_{n}.npy").astype(np.float32)[keep]; e, s, near = [], [], []
    for r, q in zip(ref, b):
        k = r > .08; k = k if k.sum() > 500 else np.ones_like(k); t = q[k] / r[k]; e.append(100 * np.median(abs(t - 1))); s.append(100 * (np.median(t) - 1)); c = r > C; g = r[c] / np.maximum(q[c], 1e-4); near.append(((g > 1.25).sum(), (g < .8).sum(), c.sum()))
    S[n] = np.array(e), np.array(s), np.array(near, float); N = S[n][2].sum(0)
    print(f"{n:6} typical {np.median(e):4.1f}%  90th {np.percentile(e, 90):4.1f}%  worst {max(e):5.1f}%  over 20%: {(np.array(e) > 20).sum():3d}/{len(e)} | close: {100 * N[0] / N[2]:3.0f}% too far, {100 * N[1] / N[2]:3.0f}% too near, each frame counted once {100 * np.mean([a / c for a, _, c in near if c > 983]):3.0f}% too far in {sum(c > 983 for _, _, c in near)} frames | scale off {np.median(np.abs(s)):.1f}% (middle {np.median(s):+.1f}%) | per walk " + " ".join(f"{np.median(np.array(e)[walk == w]):.1f}" for w in np.unique(walk)))
a = sys.argv[3]; rng = np.random.default_rng(0); L = 20; m = len(walk); B = [np.concatenate([np.arange(j, j + L) % m for j in rng.integers(0, m, m // L)]) for _ in range(1000)]      # blocks of 20 neighbouring frames: they look alike
for n in sys.argv[4:]:
    f = lambda g: "{:+.1f} to {:+.1f}".format(*np.percentile([g(i) for i in B], [2.5, 97.5])); sh = lambda n, i: 100 * S[n][2][i, 0].sum() / max(1, S[n][2][i, 2].sum())
    print(f"{n} minus {a} (95% range): typical {f(lambda i: np.median(S[n][0][i]) - np.median(S[a][0][i]))} | average {f(lambda i: np.mean(S[n][0][i] - S[a][0][i]))} | close too far {f(lambda i: sh(n, i) - sh(a, i))} points")
