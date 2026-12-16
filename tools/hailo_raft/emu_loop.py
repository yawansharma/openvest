"""Run the 7-iteration refinement loop with Hailo's quantised emulator in place of the step, on a few real frames; report how far the flow drifts from the float network (px at 1/8 res; x8 = full-res px).
usage (in hailo/, DFC venv): emu_loop.py <step_q.har> [frames...]   uses float encoders so only the step's quantisation is measured"""
import os, sys, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.expanduser("~/openvest_offline"); RAFT = OV + "/raft"
sys.path.insert(0, HERE); sys.path.insert(0, RAFT + "/src"); sys.path.insert(0, RAFT + "/src/core"); sys.path.insert(0, OV)
from argparse import Namespace
from raft_stereo import RAFTStereo
from nav.depth import StereoDepth
import split
from cpu_parts import corr_pyramid, lookup
from hailo_sdk_client import ClientRunner, InferenceContext
torch.set_num_threads(8)
args = Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=True, corr_levels=4, corr_radius=4, n_downsample=3, context_norm="batch", slow_fast_gru=True, n_gru_layers=2, mixed_precision=False)
net = RAFTStereo(args); sd_ = torch.load(RAFT + "/dl/raftstereo-realtime.pth", map_location="cpu", weights_only=True)
net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd_.items()}, strict=True); net.eval()
enc, step = split.Encoder(net), split.Step(net); sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); PT = (448 - (sd.y1 - sd.y0)) // 2
runner = ClientRunner(har=sys.argv[1]); hn = runner.get_hn_dict()["layers"]
shp2name = {tuple(l["output_shapes"][0][1:]): n for n, l in hn.items() if l["type"] == "input_layer"}
frames = [("20261214_135830_walk-9", int(x)) for x in (sys.argv[2:] or ["100", "150", "307", "371"])]
def emu(n0, n1, z0, z1, c, fl):
    t = lambda a: np.ascontiguousarray(a[0].transpose(1, 2, 0))
    d = {shp2name[(56, 84, 128)]: t(n0)[None], shp2name[(28, 42, 128)]: t(n1)[None], shp2name[(56, 84, 384)]: t(z0)[None], shp2name[(28, 42, 384)]: t(z1)[None], shp2name[(56, 84, 36)]: t(c)[None], shp2name[(56, 84, 2)]: t(fl)[None]}
    out = runner.infer(ctx, d); outs = {tuple(v.shape[1:]): v for v in (out.values() if isinstance(out, dict) else out)}
    f = lambda s: outs[s].transpose(0, 3, 1, 2); r = [f((56, 84, 128)), f((28, 42, 128)), f((56, 84, 1)), f((56, 84, 576))]
    sub = os.environ.get("SUBST", "")        # SUBST=net0,net1,dflow : replace those outputs by the float step's (to see which one carries the error)
    if sub:
        fo = [x.numpy() for x in step(*[torch.from_numpy(np.ascontiguousarray(v)) for v in (n0, n1, z0, z1, c, fl)])]
        for k, nm in enumerate(("net0", "net1", "dflow", "mask")):
            if nm in sub.split(","): r[k] = fo[k]
    return r
with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    allm = []
    for w, i in frames:
        wd = f"{OV}/captures/walks/{w}"; l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
        t = lambda im: torch.from_numpy(cv2.copyMakeBorder(cv2.cvtColor(im[sd.y0:sd.y1], cv2.COLOR_BGR2RGB), PT, 448 - (sd.y1 - sd.y0) - PT, 8, 8, cv2.BORDER_REPLICATE)).permute(2, 0, 1).float()[None]
        fl_f, fl_q = [], []
        for tag, fn in (("f", None), ("q", emu)):
            fls = []
            def sfn(*a, _fn=fn):
                return _fn(*a) if _fn else [x.numpy() for x in step(*[torch.from_numpy(np.ascontiguousarray(v)) for v in a])]
            # capture per-iteration flow by wrapping df
            hist = []
            def wrap(*a, _s=sfn):
                o = _s(*a); hist.append(o[2][0, 0].copy()); return o
            split.run_split(enc, step, t(l), t(r), 7, step_fn=wrap); fls = hist
            (fl_f if tag == "f" else fl_q).extend(fls)
        cf = np.clip(np.cumsum(fl_f, 0), *split.FLOW_CLIP); cq = np.clip(np.cumsum(fl_q, 0), *split.FLOW_CLIP); ok = (cf[-1] < -0.125) & (cf[-1] > -9.6)      # only where the vest keeps the pixel
        m = [float(np.median(np.abs(cq[k] - cf[k])[ok])) for k in range(7)]; allm.append(m); print(f"frame {i}: median |emulator - float| flow per iteration (1/8-res px):", [round(x, 2) for x in m], flush=True)
    print("MEAN final-iteration drift: %.3f px at 1/8 res = %.2f px full res" % (np.mean([m[-1] for m in allm]), 8 * np.mean([m[-1] for m in allm])))
