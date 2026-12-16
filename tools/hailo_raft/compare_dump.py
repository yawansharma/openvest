"""Where does the Hailo version drift?  usage: compare_dump.py <pi_dump.npz> <walk_dir> <frame>   (20-core machine). Prints, per tensor, mean abs error relative to the float tensor's own mean abs value."""
import os, sys, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"
sys.path.insert(0, HERE); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core"); sys.path.insert(0, OV)
from argparse import Namespace
from raft_stereo import RAFTStereo
from nav.depth import StereoDepth
import split
from cpu_parts import corr_pyramid, lookup, upsample
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
enc, step = split.Encoder(net), split.Step(net); P = np.load(sys.argv[1]); wd = sys.argv[2].rstrip("/"); i = int(sys.argv[3]); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); PT = (448 - (sd.y1 - sd.y0)) // 2
l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
t = lambda im: torch.from_numpy(cv2.copyMakeBorder(cv2.cvtColor(im[sd.y0:sd.y1], cv2.COLOR_BGR2RGB), PT, 448 - (sd.y1 - sd.y0) - PT, 8, 8, cv2.BORDER_REPLICATE)).permute(2, 0, 1).float()[None]
rel = lambda a, b: float(np.abs(a - b).mean() / (np.abs(b).mean() + 1e-9))
with torch.no_grad(): n0, n1, z0, z1, f1, f2 = [x.numpy()[0].transpose(1, 2, 0) for x in enc(t(l), t(r))]
F = dict(n0=n0, n1=n1, z0=z0, z1=z1, f1=f1, f2=f2)
print("encoder outputs, relative error (Hailo vs float):", {k: round(rel(P[k], F[k]), 3) for k in F})
# step in float, fed with float encoders; and with Hailo's encoders
def loop(n0, n1, z0, z1, f1, f2, tag):
    pyr = corr_pyramid(f1.transpose(2, 0, 1), f2.transpose(2, 0, 1)); H, W = 56, 84; x0 = np.tile(np.arange(W, dtype=np.float32), (H, 1)); flow = np.zeros((H, W), np.float32); n0 = n0.transpose(2, 0, 1)[None]; n1 = n1.transpose(2, 0, 1)[None]; z0 = z0.transpose(2, 0, 1)[None]; z1 = z1.transpose(2, 0, 1)[None]; out = []
    with torch.no_grad():
        for k in range(7):
            c = lookup(pyr, x0 + flow)[None]; fl = np.stack([flow, np.zeros_like(flow)])[None]
            a, b, df, m = [x.numpy() for x in step(*[torch.from_numpy(np.ascontiguousarray(v)) for v in (n0, n1, z0, z1, c, fl)])]; n0, n1 = a, b; flow = flow + df[0, 0]; out.append(flow.copy())
    return out
A = loop(n0, n1, z0, z1, f1, f2, "float"); B = loop(P["n0"], P["n1"], P["z0"], P["z1"], P["f1"], P["f2"], "float step on Hailo encoders")
print("flow after each iteration (px, median |diff| vs full float):")
print("  Hailo whole  :", [round(float(np.median(np.abs(P[f"flow{k}"] - A[k]))), 2) for k in range(7)])
print("  float step on Hailo encoders:", [round(float(np.median(np.abs(B[k] - A[k]))), 2) for k in range(7)])
print("  float flow median per iteration:", [round(float(np.median(a)), 2) for a in A])
