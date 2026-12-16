"""Multiply-adds per part of Fast-FoundationStereo at 448x672, 96 disparities (true counts of the original layers).  FFS venv."""
import os, sys, torch, torch.nn as nn, collections
os.environ["OMP_NUM_THREADS"] = "6"; torch.set_num_threads(6); torch.autograd.set_grad_enabled(False)
sys.path.insert(0, os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"))
ck = sys.argv[1]; m = torch.load(f"{ck}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.args.max_disp = 96; m.eval()
cur = ["other"]; acc = collections.Counter(); wts = collections.Counter(); cnt = collections.Counter()
def hook(mod, i, o):
    if isinstance(mod, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        k = mod.weight.numel(); n = o.numel() // o.shape[1]
        mac = (k * (i[0].numel() // i[0].shape[1])) if isinstance(mod, (nn.ConvTranspose2d, nn.ConvTranspose3d)) else k * n
        if isinstance(mod, (nn.ConvTranspose2d, nn.ConvTranspose3d)): mac = mod.weight.numel() * (i[0].numel() // i[0].shape[1])
        acc[cur[0]] += mac; wts[cur[0]] += mod.weight.numel(); cnt[cur[0]] += 1
    elif isinstance(mod, nn.Linear): acc[cur[0]] += mod.weight.numel() * (i[0].numel() // i[0].shape[-1]); wts[cur[0]] += mod.weight.numel()
for n, mod in m.named_modules():
    if len(list(mod.children())) == 0: mod.register_forward_hook(hook)
for name in ("feature", "stem_2", "proj_cmb", "corr_stem", "corr_feature_att", "cost_agg", "classifier", "cnet", "update_block", "spx_2_gru", "spx_gru", "sam", "cam"):
    mod = getattr(m, name); f = mod.forward
    def w(*a, _f=f, _n=name, **k):
        old = cur[0]; cur[0] = _n; o = _f(*a, **k); cur[0] = old; return o
    mod.forward = w
from core.utils.utils import InputPadder
l = torch.rand(1, 3, 448, 672) * 255; r = torch.rand(1, 3, 448, 672) * 255
m.forward(l, r, iters=4, test_mode=True, optimize_build_volume="pytorch1")
tot = 0
for k, v in acc.most_common(): print(f"{k:18s} {v/1e9:7.2f} GMAC   weights {wts[k]/1e6:6.2f} M  ({cnt[k]} convs)"); tot += v
print(f"total (4 refinement steps; feature net run on both images counted twice) {tot/1e9:.1f} GMAC")
