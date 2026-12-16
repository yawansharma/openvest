"""Cheaper settings of Fast-FoundationStereo: how much does each change the answer, and how much time does it save?  Run on the PC in the FFS venv:
  ffs_variants.py <ckpt_dir> <inputs.npz> <ids,...> <out.json>
reference = 192 disparities, 8 refinement steps, full-size picture.  'diff' = |variant - reference| in full-size pixels over pixels where both are 1..77 px."""
import os, sys, time, json, numpy as np, cv2
os.environ["OMP_NUM_THREADS"] = "6"; import torch; torch.set_num_threads(6); torch.autograd.set_grad_enabled(False)
REPO = os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"); sys.path.insert(0, REPO)
from core.utils.utils import InputPadder
ck, inp, sel, outj = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
m = torch.load(f"{ck}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.args.mixed_precision = False; m.eval()
D = np.load(inp); ids = [int(i) for i in D["ids"]]
def run(k, md, iters, scale):
    L, R = D["left"][k], D["right"][k]; H, W = L.shape[:2]
    if scale != 1: L = cv2.resize(L, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA); R = cv2.resize(R, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    l = torch.as_tensor(L).float()[None].permute(0, 3, 1, 2); r = torch.as_tensor(R).float()[None].permute(0, 3, 1, 2); h, w = l.shape[-2:]
    pad = InputPadder(l.shape, divis_by=32, force_square=False); l, r = pad.pad(l, r); m.args.max_disp = md
    t = time.perf_counter(); o = m.forward(l, r, iters=iters, test_mode=True, optimize_build_volume="pytorch1"); dt = time.perf_counter() - t
    o = pad.unpad(o.float()).reshape(h, w).numpy()
    if scale != 1: o = cv2.resize(o, (W, H), interpolation=cv2.INTER_LINEAR) / scale
    return np.nan_to_num(o).clip(0, None), dt
VARS = [("ref 192d/8it/full", 192, 8, 1.0), ("96d/8it/full", 96, 8, 1.0), ("96d/4it/full", 96, 4, 1.0), ("96d/2it/full", 96, 2, 1.0), ("96d/1it/full", 96, 1, 1.0), ("96d/4it/crop rows", 96, 4, 1.0),
        ("64d/8it/half", 64, 8, 0.5), ("64d/4it/half", 64, 4, 0.5), ("64d/2it/half", 64, 2, 0.5)]
run(ids.index(sel[0]), 96, 1, 0.5); res = {}; outs = {}
for k_id in sel:
    k = ids.index(k_id); ref = None
    for name, md, it, sc in VARS:
        if "crop" in name: continue
        o, dt = run(k, md, it, sc); outs[(k_id, name)] = o
        if ref is None: ref = o
        ok = (ref > 1) & (ref < 77) & (o > 1) & (o < 77)
        near = float(((o > 16.1) & (o < 77)).mean() * 100)     # nearer than 2 m
        res.setdefault(name, []).append(dict(id=k_id, s=dt, med=float(np.median(np.abs(o - ref)[ok])), p90=float(np.percentile(np.abs(o - ref)[ok], 90)), near2m=near))
        print(f"frame {k_id} {name:20s} {dt:5.2f}s  median diff {res[name][-1]['med']:.2f} px  90% {res[name][-1]['p90']:.2f}  nearer-than-2m {near:.0f}%", flush=True)
json.dump(res, open(outj, "w")); np.savez_compressed(outj.replace(".json", ".npz"), **{f"{a}_{b}": v for (a, b), v in outs.items()})
for name, v in res.items(): print(f"SUMMARY {name:20s} mean {np.mean([x['s'] for x in v]):.2f}s  median diff {np.mean([x['med'] for x in v]):.2f} px  90% {np.mean([x['p90'] for x in v]):.2f}")
