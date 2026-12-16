"""LightStereo-L -> ONNX pieces for the Hailo compiler.  Run in the LightStereo venv on the 20-core PC:  export_onnx.py <ckpt> <out_dir> [H W]
whole : left,right (0..255 RGB) -> init_disp (1/4 size, in 1/4-size pixels) and spx (9 up-sampling weights at full size).  The last step (apply the 9 weights to the 3x3 neighbours) is left for the CPU."""
import os, sys, types, torch, yaml
from easydict import EasyDict
REPO = os.path.expanduser("~/openvest_offline/newmodels/lightstereo/OpenStereo")
for name, path in [("stereo", REPO + "/stereo"), ("stereo.modeling", REPO + "/stereo/modeling"), ("stereo.datasets", REPO + "/stereo/datasets")]:
    m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m
sys.path.insert(0, REPO)
import timm; _o = timm.create_model
def _np(*a, **k): k["pretrained"] = False; return _o(*a, **k)
timm.create_model = _np
from stereo.modeling.models.lightstereo.lightstereo import LightStereo
import stereo.modeling.models.lightstereo.backbone as bb; bb.timm.create_model = _np
from stereo.modeling.cost_volume.cost_volume import correlation_volume
import torch.nn.functional as F
ck, out = sys.argv[1], sys.argv[2]; H = int(sys.argv[3]) if len(sys.argv) > 3 else 448; W = int(sys.argv[4]) if len(sys.argv) > 4 else 672
os.makedirs(out, exist_ok=True); torch.autograd.set_grad_enabled(False)
cfg = EasyDict(yaml.safe_load(open(REPO + "/cfgs/lightstereo/lightstereo_l_sceneflow.yaml")))
net = LightStereo(cfg.MODEL); net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"], strict=True); net.eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255; STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
class Whole(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, left, right):
        n = s.n; l = (left - MEAN) / STD; r = (right - MEAN) / STD
        fl = n.backbone(l); fr = n.backbone(r)
        vol = correlation_volume(fl[0], fr[0], n.max_disp // 4)
        enc = n.cost_agg(vol, fl)[0]
        enc = enc.reshape(enc.size(0), -1, enc.size(2), enc.size(3))
        prob = F.softmax(enc, dim=1)
        dv = torch.arange(0, n.max_disp // 4, dtype=prob.dtype).view(1, -1, 1, 1)
        init = (prob * dv).sum(1, keepdim=True)
        x = n.refine_1(fl[0]); x = n.refine_2(x, n.stem_2(l)); x = n.refine_3(x)
        return init, F.softmax(x, 1)
if __name__ == "__main__":
    print("max_disp", net.max_disp, "backbone channels", net.backbone.output_channels)
    a = torch.rand(1, 3, H, W) * 255
    ref = Whole(net)(a, a)
    torch.onnx.export(Whole(net), (a, a), f"{out}/ls_whole_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["left", "right"], output_names=["init_disp", "spx"])
    print("ok", [t.shape for t in ref])
