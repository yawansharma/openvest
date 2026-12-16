"""Viability probe: export one folded 3-D layer at the real size, so it can be compiled and profiled for the Hailo.  FFS venv.
  probe_fold_speed.py <out_dir> <kind: g333 | g133 | band17>"""
import os, sys, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold3d import Conv3dFold
out, kind = sys.argv[1:3]; D, H, W = 24, 112, 168
class P(nn.Module):
    def __init__(s):
        super().__init__()
        if kind == "g333": s.f = Conv3dFold(nn.Conv3d(32, 32, 3, padding=1), D); s.C = 32
        if kind == "g133": s.f = Conv3dFold(nn.Conv3d(28, 28, (1, 3, 3), padding=(0, 1, 1)), D); s.C = 28
        if kind == "band17": s.f = Conv3dFold(nn.Conv3d(28, 28, (17, 1, 1), padding=(8, 0, 0)), D, banded=True); s.C = 28
        s.r = nn.ReLU()
    def forward(s, x): return s.r(s.f(x))
m = P().eval(); x = torch.randn(1, D * m.C, H, W)
torch.onnx.export(m, x, f"{out}/fold_{kind}.onnx", input_names=["x"], output_names=["y"], opset_version=13, dynamo=False)
print("exported", kind, D * m.C, "channels")
