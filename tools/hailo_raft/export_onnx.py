"""Export the two Hailo pieces to ONNX (run in the compiler's Python 3.10 environment).  usage: export_onnx.py <out_dir> [H W]"""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); RAFT = os.path.expanduser("~/openvest_offline/raft")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(RAFT, "src")); sys.path.insert(0, os.path.join(RAFT, "src", "core"))
from argparse import Namespace
from raft_stereo import RAFTStereo
import split
out = sys.argv[1]; H = int(sys.argv[2]) if len(sys.argv) > 2 else 448; W = int(sys.argv[3]) if len(sys.argv) > 3 else 672; os.makedirs(out, exist_ok=True)
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(os.path.join(RAFT, "dl", "raftstereo-realtime.pth"), map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
h, w = H // 8, W // 8
with torch.no_grad():
    torch.onnx.export(split.EncL(net), (torch.rand(1, 3, H, W) * 255,), f"{out}/raft_encl_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["left"], output_names=["net0", "net1", "zqr0", "zqr1", "fmap1"])
    torch.onnx.export(split.EncR(net), (torch.rand(1, 3, H, W) * 255,), f"{out}/raft_encr_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["right"], output_names=["fmap2"])
    torch.onnx.export(split.Step(net), (torch.rand(1, 128, h, w), torch.rand(1, 128, h // 2, w // 2), torch.rand(1, 384, h, w), torch.rand(1, 384, h // 2, w // 2), torch.rand(1, 36, h, w), torch.rand(1, 2, h, w)),
                      f"{out}/raft_step_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["net0", "net1", "zqr0", "zqr1", "corr", "flow"], output_names=["net0_o", "net1_o", "dflow", "mask"])
    torch.onnx.export(split.StepNoMask(net), (torch.rand(1, 128, h, w), torch.rand(1, 128, h // 2, w // 2), torch.rand(1, 384, h, w), torch.rand(1, 384, h // 2, w // 2), torch.rand(1, 36, h, w), torch.rand(1, 2, h, w)),
                      f"{out}/raft_stepnm_{H}x{W}.onnx", opset_version=13, dynamo=False, input_names=["net0", "net1", "zqr0", "zqr1", "corr", "flow"], output_names=["net0_o", "net1_o", "dflow"])
print("exported", os.listdir(out))
