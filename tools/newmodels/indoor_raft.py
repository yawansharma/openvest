"""RAFT-Stereo (realtime) on the indoor frames of inputs_indoor.npz.   usage:
  indoor_raft.py pc    <inputs_indoor.npz> <out.npz>      20-core PC, rvenv, float, 7 iterations
  indoor_raft.py hailo <inputs_indoor.npz> <out.npz>      Raspberry Pi, models/raft_v2 on the Hailo-8, 7 iterations (stop the vest first: the chip is shared)
Same input layout as the other offline runs: rectified RGB rows y0:y1 padded to 448x672 (replicate), output cut back to 492x656 positive disparity (0 outside the rows)."""
import os, sys, time, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); mode, inp, out = sys.argv[1:4]; I = np.load(inp); ids = [int(i) for i in I["ids"]]; Y0, Y1 = int(I["y0"]), int(I["y1"]); h = Y1 - Y0; PT = (448 - h) // 2
pad = lambda im: cv2.copyMakeBorder(im[Y0:Y1], PT, 448 - h - PT, 8, 8, cv2.BORDER_REPLICATE)
if mode == "pc":
    import torch; from argparse import Namespace
    OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"; sys.path.insert(0, OV + "/tools/hailo_raft"); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core")
    from raft_stereo import RAFTStereo; import split
    torch.set_num_threads(8)
    args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
    net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval(); enc, step = split.Encoder(net), split.Step(net)
    t = lambda im: torch.from_numpy(pad(im)).permute(2, 0, 1).float()[None]
    run = lambda l, r: np.asarray(split.run_split(enc, step, t(l), t(r), 7)).reshape(448, 672)
else:
    sys.path.insert(0, HERE + "/../hailo_raft"); from pi_raft import HailoRaft
    R = HailoRaft(HERE + "/../../models/raft_v2", 7); run = lambda l, r: R.disparity(pad(l), pad(r))
res = []; ts = []
for k, i in enumerate(ids):
    t0 = time.perf_counter(); d = run(I["left"][k], I["right"][k]); ts.append(time.perf_counter() - t0)
    full = np.zeros((492, 656), np.float32); full[Y0:Y1] = d[PT:PT + h, 8:664]; res.append(full); print(i, f"{ts[-1]*1000:.0f} ms", flush=True)
if mode != "pc": R.close()
np.savez(out, ids=np.array(ids), disp=np.stack(res)); print("saved", out, "mean ms/frame (excl. first)", round(1000 * float(np.mean(ts[1:])))) 
