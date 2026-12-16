"""Export tiny one-operation ONNX models (FFS venv) to see which of the network's operations the Hailo compiler accepts."""
import sys, torch, torch.nn as nn, torch.nn.functional as F
out = sys.argv[1]; torch.autograd.set_grad_enabled(False)
C, D, H, W = 28, 24, 112, 168
class M(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.k = kind
        s.c133 = nn.Conv3d(C, C, (1, 3, 3), padding=(0, 1, 1)); s.c1711 = nn.Conv3d(C, C, (17, 1, 1), padding=(8, 0, 0))
        s.s2 = nn.Conv3d(C, 2 * C, 3, stride=2, padding=1); s.dw = nn.Conv3d(C, 2 * C, 3, stride=2, padding=1)
        s.up = nn.ConvTranspose3d(2 * C, C, (4, 4, 4), stride=2, padding=1); s.bn = nn.BatchNorm3d(C); s.inn = nn.InstanceNorm2d(C)
        s.dw3 = nn.Conv3d(C, C, 4, stride=4, groups=C)
    def forward(s, x):
        k = s.k
        if k == "conv_1x3x3": return s.c133(x)
        if k == "conv_17x1x1": return s.c1711(x)
        if k == "conv3d_s2": return s.s2(x)
        if k == "deconv3d": return s.up(torch.cat([x, x], 1)[:, :2 * C, :D // 2, :H // 2, :W // 2])
        if k == "dw_patch4": return s.dw3(x)
        if k == "trilinear": return F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        if k == "instnorm2d": return s.inn(x[:, :, 0])
        if k == "bn3d_relu": return F.relu(s.bn(x))
for k in ["conv_1x3x3", "conv_17x1x1", "conv3d_s2", "deconv3d", "dw_patch4", "trilinear", "bn3d_relu", "instnorm2d"]:
    try:
        torch.onnx.export(M(k).eval(), (torch.rand(1, C, D, H, W),), f"{out}/probe_{k}.onnx", opset_version=13, dynamo=False, input_names=["x"], output_names=["y"]); print("exported", k)
    except Exception as e: print("export failed", k, str(e)[:150])
