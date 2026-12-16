"""Depth of every Nth frame of one walk with one stereo network, on the 20-core PC.  usage:
  walk_depth.py <raft|ffs> <walk_dir> <out.npz> <stride> <max_frames> <threads> [start_file_number=1]
Frames are rectified exactly as the vest does (nav.depth.StereoDepth, 656x492).  Output: ids (N,), disp (N,492,656) float16 positive disparity in full-size pixels (0 = no value), ms (N,).
  raft: RAFT-Stereo realtime weights, float, 7 iterations, rows y0:y1 padded to 448x672 (same as the Hailo version).   ffs: Fast-FoundationStereo 20-30-48, 96 disparities, 4 refinement steps, whole picture padded to 512x672."""
import os, sys, time, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
model, wd, out, stride, mx, thr = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
os.environ["OMP_NUM_THREADS"] = str(thr); import torch; torch.set_num_threads(thr); torch.autograd.set_grad_enabled(False)
from nav.depth import StereoDepth
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); Y0, Y1 = sd.y0, sd.y1; h = Y1 - Y0; PT = (448 - h) // 2
OV = os.path.expanduser("~/openvest_offline")
if model == "raft":
    from argparse import Namespace
    RAFT = OV + "/raft"; sys.path.insert(0, OV + "/tools/hailo_raft"); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core")
    from raft_stereo import RAFTStereo; import split
    args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
    net = RAFTStereo(args); w = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in w.items()}, strict=True); net.eval(); enc, step = split.Encoder(net), split.Step(net)
    pad = lambda im: cv2.copyMakeBorder(im[Y0:Y1], PT, 448 - h - PT, 8, 8, cv2.BORDER_REPLICATE)
    t = lambda im: torch.from_numpy(pad(im)).permute(2, 0, 1).float()[None]
    def run(l, r):
        d = np.asarray(split.run_split(enc, step, t(l), t(r), 7)).reshape(448, 672); full = np.zeros((492, 656), np.float32); full[Y0:Y1] = d[PT:PT + h, 8:664]; return full
else:
    sys.path.insert(0, OV + "/newmodels/fastfoundationstereo/repo"); from core.utils.utils import InputPadder
    m = torch.load(OV + "/newmodels/fastfoundationstereo/dl/ffs_weights/20-30-48/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.args.max_disp = 96; m.eval()
    def run(l, r):
        a = torch.as_tensor(l).float()[None].permute(0, 3, 1, 2); b = torch.as_tensor(r).float()[None].permute(0, 3, 1, 2); p = InputPadder(a.shape, divis_by=32, force_square=False); a, b = p.pad(a, b)
        o = m.forward(a, b, iters=4, test_mode=True, optimize_build_volume="pytorch1"); return np.nan_to_num(p.unpad(o.float()).reshape(492, 656).numpy()).clip(0, None)
n = len(os.listdir(wd + "/left")); start = int(sys.argv[7]) if len(sys.argv) > 7 else 1; ids = list(range(start, n + 1, stride))[:mx]; D = []; T = []
for k, i in enumerate(ids):
    l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); l = cv2.cvtColor(l, cv2.COLOR_BGR2RGB); r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter(); d = run(l, r); T.append(time.perf_counter() - t0); D.append(d.astype(np.float16))
    if k % 10 == 0: print(model, os.path.basename(wd), k, "/", len(ids), f"{T[-1]*1000:.0f} ms", flush=True)
np.savez(out, ids=np.array(ids), disp=np.stack(D), ms=np.array(T) * 1000, f=sd.f, B=sd.B); print("saved", out, "mean ms/frame", round(1000 * float(np.mean(T[1:]))))
