"""List every 3-D layer of the cost-volume part (name, kind, kernel, stride, padding, channels, input shape at 96 disparities).  FFS venv."""
import os, sys, torch, torch.nn as nn
torch.set_num_threads(6); torch.autograd.set_grad_enabled(False)
sys.path.insert(0, os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"))
m = torch.load(f"{sys.argv[1]}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.args.max_disp = 96; m.eval()
rows = []
for n, mod in m.named_modules():
    if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d, nn.BatchNorm3d, nn.InstanceNorm3d, nn.Upsample, nn.MultiheadAttention)) or "Attention" in type(mod).__name__:
        mod.register_forward_hook(lambda mo, i, o, n=n: rows.append((n, type(mo).__name__, getattr(mo, "kernel_size", ""), getattr(mo, "stride", ""), getattr(mo, "padding", ""), getattr(mo, "in_channels", ""), getattr(mo, "out_channels", ""), tuple(i[0].shape) if torch.is_tensor(i[0]) else "", tuple(o.shape) if torch.is_tensor(o) else "")))
l = torch.rand(1, 3, 448, 672) * 255; r = torch.rand(1, 3, 448, 672) * 255
m.forward(l, r, iters=1, test_mode=True, optimize_build_volume="pytorch1")
for x in rows:
    if x[0].startswith(("cost_agg", "corr", "classifier", "gwc", "volume")) or "agg" in x[0]: print(*x, sep=" | ")
