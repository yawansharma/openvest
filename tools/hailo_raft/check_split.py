"""Proves the split is a correct rewrite of the full network (float32, no Hailo): compares with the unsplit RAFT-Stereo on real frames.  usage: check_split.py <walk_dir> <frame ids...>"""
import os, sys, json, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); RAFT = os.path.expanduser("~/openvest_offline/raft")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(RAFT, "src")); sys.path.insert(0, os.path.join(RAFT, "src", "core")); sys.path.insert(0, os.path.expanduser("~/openvest_offline"))
from argparse import Namespace
from raft_stereo import RAFTStereo
from utils.utils import InputPadder
from nav.depth import StereoDepth
import split
torch.set_num_threads(4)
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(os.path.join(RAFT, "dl", "raftstereo-realtime.pth"), map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
enc, step = split.Encoder(net), split.Step(net); d = sys.argv[1].rstrip("/"); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0))
for i in map(int, sys.argv[2:]):
    l, r = sd.rectify(cv2.imread(f"{d}/left/{i:06d}.jpg"), cv2.imread(f"{d}/right/{i:06d}.jpg"))
    a = torch.from_numpy(cv2.cvtColor(l[sd.y0:sd.y1], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None]; b = torch.from_numpy(cv2.cvtColor(r[sd.y0:sd.y1], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None]
    pad = InputPadder(a.shape, divis_by=32); a, b = pad.pad(a, b)
    with torch.no_grad(): _, fl = net(a, b, iters=7, test_mode=True)
    ref = (-fl[0, 0]).numpy(); mine = split.run_split(enc, step, a, b, 7)
    e = np.abs(ref - mine); print(f"frame {i}: input {tuple(a.shape[2:])}  max diff {e.max():.4f} px, mean diff {e.mean():.5f} px (disparity range {ref.min():.1f}..{ref.max():.1f})")
