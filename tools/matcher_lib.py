"""Other stereo matchers (BANet-2D, HITNet) for recorded walks, offline on the 20-core machine only.
Same rectification, rows, disparity limits, temporal filter, float16 output and version stamp as nav/depth.py, so the result can be used as CACHE_TAG=<tag>.
usage (library): run(method, walk_dir, first_frame, last_frame)  ->  <walk>/<method>parts/<first>.npz
methods: banet_sf (BANet-2D, SceneFlow weights), banet_kitti (BANet-2D, KITTI weights), hitnet (TinyHITNet, SceneFlow weights)"""
import os, sys, time, json, hashlib, numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OV = os.path.join(HERE, "..")
M = os.environ.get("MATCHERS", os.path.expanduser("~/openvest_offline/matchers"))
sys.path.insert(0, OV)
from nav.depth import StereoDepth, TemporalFilter
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4"))); cv2.setNumThreads(1)
_net = {}


def _safe_load(path):
    """The TinyHITNet checkpoint is a Lightning file: tensors plus a pickled training-callback object. Load it with an unpickler that only
    allows tensor-rebuilding functions and turns every pytorch_lightning class into an empty stub (nothing from the file is executed)."""
    import pickle
    class Stub:
        def __init__(self, *a, **k): pass
        def __setstate__(self, s): pass
    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("pytorch_lightning") or mod.startswith("lightning"): return Stub
            if (mod, name) in (("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"), ("builtins", "set"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple")): return getattr(__import__(mod, fromlist=[name]), name)
            if mod == "torch" and (name.endswith("Storage") or name in ("Size", "device")): return getattr(torch, name)
            raise pickle.UnpicklingError("blocked global %s.%s" % (mod, name))
    class PM:                                                                          # minimal pickle_module for torch.load
        Unpickler = U
        load = staticmethod(pickle.load); __name__ = "pickle"
        UnpicklingError = pickle.UnpicklingError
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=PM)


def _load(method):
    if method in _net: return _net[method]
    if method.startswith("banet"):
        import timm; _orig = timm.create_model
        def _cm(*a, **k):                                                              # the checkpoint holds every weight; do not download another one
            m = _orig(*a, **{**k, "pretrained": False})
            if not hasattr(m, "act1"): m.act1 = torch.nn.Identity()                    # newer timm folds the stem activation into bn1
            return m
        timm.create_model = _cm
        b2 = os.path.join(M, "ban", "BANet", "banet-2d"); sys.path.insert(0, b2)
        from core.BANet import BANet
        from core.utils.utils import InputPadder
        net = BANet(None); f = os.path.join(M, "dl", "ban", "BANet", "banet-2d", "kitti.pth" if method == "banet_kitti" else "sceneflow.pth")
        sd = torch.load(f, map_location="cpu", weights_only=True); sd = sd.get("state_dict", sd)
        net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}, strict=True); net.eval()
        def fn(l, r, maxd):                                                           # l, r: RGB uint8 (h, w, 3) -> disparity (h, w)
            a = torch.from_numpy(l).permute(2, 0, 1).float()[None]; b = torch.from_numpy(r).permute(2, 0, 1).float()[None]
            p = InputPadder(a.shape, divis_by=32); a, b = p.pad(a, b)
            with torch.no_grad(): o = net(a, b, max_disp=maxd)
            return p.unpad(o)[0, 0].numpy()
    elif method == "hitnet":
        h = os.path.join(M, "hit", "TinyHITNet"); sys.path.insert(0, h)
        from models import HITNet_SF
        net = HITNet_SF(); ck = _safe_load(os.path.join(h, "ckpt", "hitnet_sf_finalpass.ckpt"))
        sd = ck.get("state_dict", ck); sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True); net.eval()
        def fn(l, r, maxd):
            a = torch.from_numpy(l).permute(2, 0, 1).float()[None] / 255 * 2 - 1; b = torch.from_numpy(r).permute(2, 0, 1).float()[None] / 255 * 2 - 1   # TinyHITNet: 0..1 RGB, then *2-1
            with torch.no_grad(): o = net(a, b)
            return o["disp"][0, 0].numpy()
    else: raise ValueError(method)
    _net[method] = fn; return fn


def _norm(x):
    """Per-image, per-colour-channel mean/std normalisation. The two cameras differ in brightness/colour (left and right channel means differ by ~7); networks trained on
    synthetic pairs (SceneFlow) then saturate at the maximum disparity on real frames (measured: 98% of pixels > 77 px), with this step they work."""
    x = x.astype(np.float32); return np.clip((x - x.mean((0, 1))) / (x.std((0, 1)) + 1e-3) * 60 + 128, 0, 255).astype(np.uint8)


def disparity_pair(method, sd, lf, rf):
    l, r = sd.rectify(lf, rf); l = cv2.cvtColor(l[sd.y0:sd.y1], cv2.COLOR_BGR2RGB); r = cv2.cvtColor(r[sd.y0:sd.y1], cv2.COLOR_BGR2RGB)
    if os.environ.get("NORM", "1") == "1": l, r = _norm(l), _norm(r)
    return _load(method)(l, r, 192)                                      # BANet is built for 192 (its first layer expects 48 cost-volume planes)


def run(method, d, a0, a1):
    WARM = 4
    meta = json.load(open(d + "/meta.json")); SIZE = tuple(meta.get("size", (656, 492)))
    allids = [json.loads(l)["i"] for l in open(d + "/decisions.jsonl") if "mark" not in l]; ids = allids[max(0, a0 - WARM):a1]; skip = a0 - max(0, a0 - WARM)
    sd = StereoDepth(size=SIZE, rows=(0.12, 1.0)); tf = TemporalFilter(); out = []; t0 = time.time()
    for n, i in enumerate(ids):
        lf = cv2.imread(f"{d}/left/{i:06d}.jpg"); rf = cv2.imread(f"{d}/right/{i:06d}.jpg")
        disp = disparity_pair(method, sd, lf, rf).astype(np.float32)
        disp[(disp <= 1.0) | (disp >= sd.max_disp - 3.0) | ~np.isfinite(disp)] = np.nan
        disp = tf.update(disp); dep = np.full(SIZE[::-1], np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): dep[sd.y0:sd.y1] = sd.f * sd.B / disp
        if n >= skip: out.append(dep.astype(np.float16))
        if n % 10 == 0: print(f"  {method} {os.path.basename(d)}@{a0} {n}/{len(ids)}  {(time.time()-t0)/(n+1):.2f} s/frame", flush=True)
    od = d + "/%sparts" % method; os.makedirs(od, exist_ok=True); np.savez(od + "/%06d.tmp.npz" % a0, depth=np.stack(out)); os.replace(od + "/%06d.tmp.npz" % a0, od + "/%06d.npz" % a0)
    print("done", method, os.path.basename(d), len(ids), "frames", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": run(sys.argv[1], sys.argv[2].rstrip("/"), int(sys.argv[3]), int(sys.argv[4]))
