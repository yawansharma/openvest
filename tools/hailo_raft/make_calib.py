"""Calibration data for the Hailo quantiser: real rectified frames from the recorded walks (different places), and the matching inputs of the refinement step taken from float runs.
usage: make_calib.py <out.npz> <n_frames> ; step samples are taken at refinement iterations 0, 3 and 6"""
import os, sys, json, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); RAFT = os.path.expanduser("~/openvest_offline/raft"); OV = os.path.expanduser("~/openvest_offline")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(RAFT, "src")); sys.path.insert(0, os.path.join(RAFT, "src", "core")); sys.path.insert(0, OV)
from argparse import Namespace
from raft_stereo import RAFTStereo
from utils.utils import InputPadder
from nav.depth import StereoDepth
import split
torch.set_num_threads(4)
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(os.path.join(RAFT, "dl", "raftstereo-realtime.pth"), map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
enc, step = split.Encoder(net), split.Step(net); W = OV + "/captures/walks/"; walks = sorted(os.listdir(W)); N = int(sys.argv[2]); rng = np.random.default_rng(1)
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); L = []; R = []; S = {k: [] for k in ("net0", "net1", "zqr0", "zqr1", "corr", "flow")}; used = []
picks = [(walks[k % len(walks)], k // len(walks)) for k in range(N)]
for w, rep in picks:
    ids = [json.loads(l)["i"] for l in open(W + w + "/decisions.jsonl") if '"mark"' not in l]; i = ids[int(len(ids) * rng.uniform(0.1, 0.9))]; used.append(f"{w}:{i}")
    l, r = sd.rectify(cv2.imread(f"{W}{w}/left/{i:06d}.jpg"), cv2.imread(f"{W}{w}/right/{i:06d}.jpg"))
    a = torch.from_numpy(cv2.cvtColor(l[sd.y0:sd.y1], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None]; b = torch.from_numpy(cv2.cvtColor(r[sd.y0:sd.y1], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None]
    pad = InputPadder(a.shape, divis_by=32); a, b = pad.pad(a, b); L.append(a[0].permute(1, 2, 0).numpy()); R.append(b[0].permute(1, 2, 0).numpy())
    grab = {"k": 0}
    def sfn(*x, _g=grab):
        out = [t.numpy() for t in step(*[torch.from_numpy(np.ascontiguousarray(v)) for v in x])]
        if _g["k"] in (0, 2, 4, 6):
            for key, v in zip(S, x): S[key].append(np.ascontiguousarray(v[0].transpose(1, 2, 0)))
        _g["k"] += 1; return out
    split.run_split(enc, step, a, b, 7, step_fn=sfn); print(len(L), w, i, flush=True)
np.savez(sys.argv[1], left=np.stack(L), right=np.stack(R), used=np.array(used), **{k: np.stack(v) for k, v in S.items()}); print("saved", {k: np.stack(v).shape for k, v in S.items()})
