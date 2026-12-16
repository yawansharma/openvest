"""Where does Fast-FoundationStereo spend its time on the CPU, and does a smaller disparity range change the answer?  Run on the 20-core PC in the FFS venv:
  ffs_profile.py <ckpt_dir> <inputs.npz> <ids,...> [max_disp ...]      (6 threads)"""
import os, sys, time, numpy as np
os.environ["OMP_NUM_THREADS"] = "6"; import torch; torch.set_num_threads(6); torch.autograd.set_grad_enabled(False)
REPO = os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"); sys.path.insert(0, REPO)
from core.utils.utils import InputPadder
ck, inp, sel = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]; mds = [int(x) for x in sys.argv[4:]] or [192]
m = torch.load(f"{ck}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.args.valid_iters = 8; m.eval()
T = {}
def timed(mod, name, attr="forward"):
    f = getattr(mod, attr)
    def w(*a, **k):
        t = time.perf_counter(); o = f(*a, **k); T[name] = T.get(name, 0) + time.perf_counter() - t; return o
    setattr(mod, attr, w)
for n, mod in (("features(EdgeNeXt+deconv)", m.feature), ("stem_2", m.stem_2), ("proj_cmb", m.proj_cmb), ("corr_stem(3D)", m.corr_stem), ("corr_feature_att", m.corr_feature_att), ("cost_agg hourglass(3D)", m.cost_agg), ("classifier(3D)", m.classifier), ("cnet", m.cnet), ("GRU update_block", m.update_block), ("mask upsample", m.spx_2_gru), ("spx_gru", m.spx_gru)): timed(mod, n)
import core.foundation_stereo as FS
for fn in ("build_gwc_volume_optimized_pytorch1", "build_concat_volume_optimized_pytorch1", "disparity_regression", "context_upsample"):
    if hasattr(FS, fn):
        f = getattr(FS, fn)
        def mk(f, fn):
            def w(*a, **k):
                t = time.perf_counter(); o = f(*a, **k); T[fn] = T.get(fn, 0) + time.perf_counter() - t; return o
            return w
        setattr(FS, fn, mk(f, fn))
D = np.load(inp); ids = [int(i) for i in D["ids"]]; res = {}
for md in mds:
    m.args.max_disp = md; outs = []
    for i in sel:
        k = ids.index(i); l = torch.as_tensor(D["left"][k]).float()[None].permute(0, 3, 1, 2); r = torch.as_tensor(D["right"][k]).float()[None].permute(0, 3, 1, 2); H, W = l.shape[-2:]
        pad = InputPadder(l.shape, divis_by=32, force_square=False); l, r = pad.pad(l, r)
        m.forward(l, r, iters=8, test_mode=True, optimize_build_volume="pytorch1"); T.clear(); t0 = time.perf_counter()
        o = m.forward(l, r, iters=8, test_mode=True, optimize_build_volume="pytorch1"); tt = time.perf_counter() - t0
        outs.append(pad.unpad(o.float()).reshape(H, W).numpy())
        print(f"max_disp {md} frame {i}: total {tt:.2f}s  (padded {tuple(l.shape[-2:])})"); 
        for k2, v in sorted(T.items(), key=lambda x: -x[1]): print(f"    {k2:28s} {v*1000:7.0f} ms")
    res[md] = outs
b = res[mds[0]]
for md in mds[1:]:
    for i, a, c in zip(sel, b, res[md]):
        ok = (a > 1) & (a < 77) & (c > 1) & (c < 77); print(f"frame {i}: max_disp {mds[0]} vs {md}: median |diff| {np.median(np.abs(a-c)[ok]):.2f} px, 90% {np.percentile(np.abs(a-c)[ok],90):.2f} px")
