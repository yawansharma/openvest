"""How far is the Hailo (int8) RAFT from the float RAFT on the same padded inputs?   usage: compare_pi.py <pi_disparity.npz> <walk_dir>   (run on the 20-core machine, rvenv)"""
import os, sys, json, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"
sys.path.insert(0, HERE); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core"); sys.path.insert(0, OV)
from argparse import Namespace
from raft_stereo import RAFTStereo
from nav.depth import StereoDepth
import split
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
enc, step = split.Encoder(net), split.Step(net); D = np.load(sys.argv[1]); wd = sys.argv[2].rstrip("/"); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0))
F, B = 537.0, 0.06; PT = (448 - (sd.y1 - sd.y0)) // 2; allr = []
for i, dh in zip(D["ids"], D["disp"]):
    l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
    pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im[sd.y0:sd.y1], cv2.COLOR_BGR2RGB), PT, 448 - (sd.y1 - sd.y0) - PT, 8, 8, cv2.BORDER_REPLICATE)
    t = lambda im: torch.from_numpy(pad(im)).permute(2, 0, 1).float()[None]
    df = split.run_split(enc, step, t(l), t(r), 7)[0, 0].numpy() if False else split.run_split(enc, step, t(l), t(r), 7); df = np.asarray(df).reshape(448, 672)
    with torch.no_grad(): _, fu = net(t(l), t(r), iters=7, test_mode=True)
    print('   split vs original float net: max diff', float(np.abs(-fu.numpy().reshape(448, 672) - df).max()), 'px')
    h = sd.y1 - sd.y0; a, b = dh[PT:PT + h, 8:664], df[PT:PT + h, 8:664]; ok = (b > 1) & (b < 77); e = np.abs(a - b)[ok]
    near = ok & (b > F * B / 3.0); far = ok & (b < F * B / 8.0)
    print(f"frame {i}: |hailo-float| median {np.median(e):.2f} px, 90% {np.percentile(e,90):.2f} px, >2px {100*(e>2).mean():.1f}%;  float disparity median {np.median(b[ok]):.1f}, hailo median {np.median(a[ok]):.1f}; near(<3 m) median err {np.median(np.abs(a-b)[near]) if near.any() else float('nan'):.2f}, far(>8 m) {np.median(np.abs(a-b)[far]) if far.any() else float('nan'):.2f}")
    allr.append(e)
e = np.concatenate(allr); print(f"ALL: median {np.median(e):.2f} px, 90% {np.percentile(e,90):.2f} px, 99% {np.percentile(e,99):.2f} px")
