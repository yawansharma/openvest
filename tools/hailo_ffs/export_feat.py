"""Fast-FoundationStereo -> ONNX pieces for the Hailo compiler.  Run in the FFS venv on the 20-core PC:
  export_feat.py <ckpt_dir> <out_dir> [H W]
feat: image (0..255 RGB, 1x3xHxW) -> the four feature maps (1/4,1/8,1/16,1/32) exactly as the network's own extractor makes them."""
import os, sys, torch
os.environ["TORCH_COMPILE_DISABLE"] = "1"
REPO = os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"); sys.path.insert(0, REPO)
ck, out = sys.argv[1], sys.argv[2]; H = int(sys.argv[3]) if len(sys.argv) > 3 else 448; W = int(sys.argv[4]) if len(sys.argv) > 4 else 672
os.makedirs(out, exist_ok=True); torch.autograd.set_grad_enabled(False)
m = torch.load(f"{ck}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.eval()
from core.foundation_stereo import normalize_image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xca_rewrite import XBlock
import copy
orig = copy.deepcopy(m.feature)
for st in (1, 2, 3): m.feature.stages[st].blocks[-1] = XBlock(m.feature.stages[st].blocks[-1], H // 2 ** (st + 2), W // 2 ** (st + 2)).eval()    # attention blocks in the form the Hailo compiler reads
class Feat(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.f = m.feature
    def forward(s, x): return tuple(s.f(normalize_image(x)))
x0 = torch.rand(1, 3, H, W) * 255
for a, b in zip(orig(normalize_image(x0)), Feat(m)(x0)): print("feature map", tuple(a.shape), "max |rewritten - original| =", float((a - b).abs().max()), " (values ~%.2f)" % float(a.abs().mean()))
torch.onnx.export(Feat(m), (torch.rand(1, 3, H, W) * 255,), f"{out}/ffs_feat_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["image"], output_names=["f4", "f8", "f16", "f32"])
print("ok", os.listdir(out))
