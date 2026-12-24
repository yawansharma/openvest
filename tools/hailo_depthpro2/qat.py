#!/usr/bin/env python3
"""Retrain Depth Pro 2 S so that it still copies the original model when its numbers are rounded the way the Hailo-8 rounds them.
Teacher = the released model, full precision, same picture.  Student = the graph we compile (export_dp2s.HailoDP2S, class/register tokens apart), with
  * weights rounded to 8 bits per output channel, values between layers to 8 bits per tensor (16 bits around additions and at the output, as in recipe p9)
  * NOISE > 0: every rounded tensor also gets a random gain, a random offset and a random per-channel offset, new for each picture, because
    neither of Hailo's simulators predicts the chip: the student has to stand errors of this kind, not one exact pattern of them.
The held-apart walks (val) are never trained on.  The 48 chip-test pictures are not in the file at all.
usage: SPLIT=1 qat.py <data.npz> <out dir> [steps=4000] [batch=48] [noise=1.0] [lr=5e-4] [rot=rot+v] [scale=1.0] [start=<best.pt>] [wide=<regex>] [blame=<shard>/<shards>]
start = begin from an earlier result (same rot and seed!).  wide = names of the roundings that get 16 bits instead of 8.
jobs = with blame: a file of "name<TAB>regex" lines to test instead, each with <reps> different random errors; the gain is measured against no 16 bits with the SAME errors.
extra = a second .npz of varied public photos (make_extra.py); <frac> of every training batch comes from it.  Scores and number ranges still use walk pictures only.
blame = no training: give 16 bits to one group or one spot at a time and print how much better the scores get.
dark = this share of every training batch is made as dark as a night picture (mean brightness 4 to 40 of 255, sensor noise); 1 in 8 range pictures too, and scores are also given for darkened val pictures.
scale = how strongly the picture-wide error (everything too far or too near) counts in training.
lr is relative: the largest step of a tensor is lr times the typical size of its own numbers.  (Block 0's query weights are about 1e-6, because of TEMPER and
the attention scale, so one ordinary step size for all tensors would wreck them.)"""
import os, sys, re, time, json, math, numpy as np, cv2, torch, torch.nn.functional as F
os.environ["SPLIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_dp2s as E
from rotate import rotate, rotate_v
data, out = sys.argv[1], sys.argv[2]
opt = dict(steps=4000, batch=48, noise=1.0, lr=5e-4, calib=256, log=100, val=500, hours=9.0, gpu_gb=0.0, rot="", seed=0, scale=1.0, start="", wide="", blame="", jobs="", reps=8, extra="", frac=0.5, dark=0.0); opt.update({k: type(opt[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
os.makedirs(out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); W, H = 256, 192
MEAN = torch.tensor([123.675, 116.28, 103.53], device=dev).view(1, 3, 1, 1); STD = torch.tensor([58.395, 57.12, 57.375], device=dev).view(1, 3, 1, 1)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Rounder:
    """Rounds named tensors; remembers each tensor's range.  mode: off | see (record ranges) | on"""
    def __init__(self): self.r, self.mode, self.noise, self.wide = {}, "off", 0.0, None

    def __call__(self, name, x, bits=8):
        if self.mode == "off": return x
        asked = bits; bits = 16 if self.wide and bits == 8 and self.wide.search(name) else bits      # "asked" keeps the random numbers the same with and without 16 bits
        lo, hi = x.detach().amin().clamp(max=0), x.detach().amax().clamp(min=0)
        if self.mode == "see" or name not in self.r:
            a = self.r.get(name); self.r[name] = (lo, hi) if a is None else (torch.minimum(a[0], lo), torch.maximum(a[1], hi))
            if self.mode == "see": return x
        a = self.r[name]
        if torch.is_grad_enabled(): a = self.r[name] = (a[0].lerp(lo, 0.02), a[1].lerp(hi, 0.02))
        lo, hi = a
        if self.noise and asked == 8: lo, hi = (v * (1 + 0.1 * self.noise * (torch.rand((), device=x.device) - 0.3)) for v in (lo, hi))   # the range found at compile time differs a little
        step = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-9); zero = (-lo / step).round(); q = (x / step).round().clamp(-zero, 2 ** bits - 1 - zero) * step
        y = x.clamp(-zero * step, (2 ** bits - 1 - zero) * step); y = y + (q - y).detach()
        if self.noise:
            B = x.shape[0]; one = (B,) + (1,) * (x.dim() - 1); ch = list(one); ch[1 if x.dim() == 4 and "att" not in name else -1] = x.shape[1 if x.dim() == 4 and "att" not in name else -1]
            n = self.noise * (torch.rand(one, device=x.device) < 0.7)                     # some tensors come through clean
            y = y * (1 + 0.01 * n * torch.randn(one, device=x.device))
            if asked == 8 and "soft" not in name: y = y + step * n * (0.4 * torch.randn(one, device=x.device) + 0.4 * torch.randn(ch, device=x.device))
        return y


R = Rounder()


def wq(w, dim=0):
    if R.mode != "on": return w
    s = (w.detach().abs().amax([d for d in range(w.dim()) if d != dim], keepdim=True) / 127).clamp(min=1e-12); return w + ((w / s).round() * s - w).detach()


def lin(name, m, x, to_add=False):
    y = F.linear(x, wq(m.weight), m.bias); return R(name, y, 16 if to_add else 8)


def norm(name, m, x):
    c = R(name + ".c", x - x.mean(-1, keepdim=True)); y = c / (c.square().mean(-1, keepdim=True) + m.eps).sqrt()
    return R(name, y * m.weight + m.bias)


def block(i, b, p, t, npt):
    n = f"b{i}."; B = t.shape[0]; y = torch.cat([norm(n + "n1p", b.n1, p), norm(n + "n1t", b.n1, t)], 1); shape = (B, b.n, b.heads, b.d)
    def rope(k, z): return R(n + k + "r", R(n + k + "c", z * b.cos) + R(n + k + "s", b.turn(z) * b.sin), 8)
    q = rope("q", lin(n + "q", b.q, y)).reshape(shape).transpose(1, 2); k = rope("k", lin(n + "k", b.k, y)).reshape(shape).transpose(1, 2)
    v = lin(n + "v", b.v, y).reshape(shape).transpose(1, 2)
    att = R(n + "att.soft", torch.softmax(R(n + "att", q @ k.transpose(-1, -2)), -1)); o = R(n + "o", (att @ v).transpose(1, 2).reshape(B, b.n, b.c))
    def mlp(s, z): return lin(n + "fc2" + s, b.mlp.fc2, R(n + "gelu" + s, F.gelu(lin(n + "fc1" + s, b.mlp.fc1, norm(n + "n2" + s, b.n2, z)))), True)
    t = R(n + "a1t", t + lin(n + "pt", b.proj, o[:, npt:], True), 16); t = R(n + "a2t", t + mlp("t", t), 16)
    if b.keep is None: p = R(n + "a1p", p + lin(n + "pp", b.proj, o[:, :npt], True), 16); p = R(n + "a2p", p + mlp("p", p), 16)
    return p, t


def conv(name, m, x, bits=8):
    if isinstance(m, torch.nn.ConvTranspose2d): y = F.conv_transpose2d(x, wq(m.weight, 1), m.bias, m.stride, m.padding, m.output_padding, m.groups, m.dilation)
    else: y = F.conv2d(x, wq(m.weight), m.bias, m.stride, m.padding, m.dilation, m.groups)
    return R(name, y, bits)


def seq(name, s, x, last=8):
    mods = [m for m in (s.modules() if isinstance(s, torch.nn.Module) else s) if not list(m.children()) and not isinstance(m, torch.nn.Identity)]
    for j, m in enumerate(mods):
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            relu = j + 1 < len(mods) and isinstance(mods[j + 1], torch.nn.ReLU)
            x = conv(f"{name}.{j}", m, x, last if j >= len(mods) - 2 and not any(list(k.parameters()) for k in mods[j + 1:]) else (0 if relu else 8) or 16)
        elif isinstance(m, torch.nn.ReLU): x = F.relu(x); x = x if j == len(mods) - 1 else R(f"{name}.{j}", x)
        else: raise SystemExit(f"unexpected layer {m}")
    return x


def student(m, x):
    t = conv("patch", m.patch, R("in", x)).flatten(2).transpose(1, 2); p = torch.cat([m.cls, m.reg], 1).expand(x.shape[0], -1, -1); feats = []
    for i, b in enumerate(m.blocks):
        p, t = block(i, b, p, t, m.npt)
        if i in m.taps: feats.append(R(f"tap{i}", t))
    pyr = [seq(f"re{j}", l, f.transpose(1, 2).reshape(x.shape[0], -1, m.gh, m.gw)) for j, (l, f) in enumerate(zip(m.reassemble, feats))]
    d = m.decoder; z = None
    for i in range(len(pyr) - 1, -1, -1):
        c = conv(f"d{i}.in", d.convs[i], pyr[i], 16); fu = d.fusions[i]
        def res(n, r, u): return R(n + ".sum", u + seq(n, r.residual, u, 16), 16)
        if z is None: z = c
        else: z = R(f"d{i}.add", z + res(f"d{i}.r1", fu.resnet1, c), 16)
        z = conv(f"d{i}.up", fu.deconv, R(f"d{i}.r2o", res(f"d{i}.r2", fu.resnet2, z))); z = conv(f"d{i}.out", fu.out_conv, z, 8 if i == 0 else 16)
    return seq("head", m.head, z, 16)


@torch.no_grad()
def smooth(m, x, alpha=0.5):
    """The rescaling of smooth_dp2s.py, done here on the PyTorch weights (the output does not change)."""
    st, hooks = {}, []
    def see(k): return lambda _m, _i, o: st.__setitem__(k, torch.maximum(st.get(k, torch.zeros(o.shape[-1], device=o.device)), o.abs().flatten(0, -2).amax(0)))
    for i, b in enumerate(m.blocks):
        for k in ("n1", "n2", "q", "k", "v"): hooks.append(getattr(b, k).register_forward_hook(see((i, k))))
    for im in x: m(im[None])                     # the export model itself, one picture at a time
    for h in hooks: h.remove()
    def fac(a, w): s = a.clamp(min=1e-5) ** alpha / w.clamp(min=1e-5) ** (1 - alpha); return s / s.log().mean().exp()
    def rows(l, f):
        l.weight.mul_(f[:, None])
        if l.bias is not None: l.bias.mul_(f)
    for i, b in enumerate(m.blocks):
        T = b.turn.weight.abs() > 0.5; aq, ak = st[i, "q"].clone(), st[i, "k"].clone(); Tn = (T | T.t() | torch.eye(len(T), dtype=torch.bool, device=T.device)).float()
        for _ in range(4): aq, ak = (Tn * aq[None]).amax(1), (Tn * ak[None]).amax(1)
        u = (aq.clamp(min=1e-5) / ak.clamp(min=1e-5)).sqrt(); rows(b.q, 1 / u); rows(b.k, u)
        t = fac(st[i, "v"], b.proj.weight.abs().amax(0)); rows(b.v, 1 / t); b.proj.weight.mul_(t[None])
        for ln, ls, key in ((b.n1, (b.q, b.k, b.v), "n1"), (b.n2, (b.mlp.fc1,), "n2")):
            s = fac(st[i, key], torch.stack([l.weight.abs().amax(0) for l in ls]).amax(0)); ln.weight.div_(s); ln.bias.div_(s)
            for l in ls: l.weight.mul_(s[None])


z = np.load(data); B0, off, val = z["blob"], z["off"], z["val"]
if dev == "cuda" and opt["gpu_gb"]: torch.cuda.set_per_process_memory_fraction(min(1.0, opt["gpu_gb"] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))   # shared card
def load(want, blob=None, off=off, val=val, dev=dev):                                  # one picture at a time straight to the card: the shared machine has little free RAM
    blob = B0 if blob is None else blob; k = np.flatnonzero(val == want); t = torch.empty((len(k), 3, 240, 320), dtype=torch.uint8, device=dev)
    for n, q in enumerate(k): t[n] = torch.from_numpy(cv2.cvtColor(cv2.imdecode(blob[off[q]:off[q + 1]], 1), cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    return t


tr, va = load(False), load(True); B0 = None; ex = None
if opt["extra"]: z = np.load(opt["extra"]); ex = load(False, z["blob"], z["off"], np.zeros(len(z["off"]) - 1, bool), "cpu"); say(len(ex), "extra pictures")
del z; say(f"{len(tr)} training pictures, {len(va)} from walks held apart, on {dev}, {opt}")
full = lambda u: (F.interpolate(u.float(), (H, W), mode="area") .round() - MEAN) / STD


GD = torch.Generator(device=dev).manual_seed(1000 + opt["seed"])                         # its own random numbers, so that everything else is the same as in a run without dark pictures


def darken(u, g):
    """u: pictures 0..1.  Mean brightness 4..40 of 255; a random curve keeps lamps bright in some of them; then sensor noise."""
    r = lambda: torch.rand(len(u), 1, 1, 1, device=u.device, generator=g); v = u.clamp(1e-4, 1) ** (1 + 1.5 * r()); goal = 4 * 10 ** r() / 255
    return v * (goal / v.mean((1, 2, 3), keepdim=True)).clamp(max=1) + (0.3 + 1.7 * r()) / 255 * torch.randn(u.shape, device=u.device, generator=g)


def full_dark(u, g): return ((darken(F.interpolate(u.float(), (H, W), mode="area") / 255, g).clamp(0, 1) * 255).round() - MEAN) / STD


def batch(n):
    u = tr[torch.randint(len(tr), (n,), device=dev)]
    if ex is not None: k = round(n * opt["frac"]); u[:k] = ex[torch.randint(len(ex), (k,))].to(dev)      # kept in ordinary memory: 3.7 GB
    u = u.float() / 255; r = lambda *s: torch.rand(*s, device=dev)
    zoom = torch.where(r(n) < 0.4, torch.ones(n, device=dev), 0.6 + 0.4 * r(n)); flip = torch.where(r(n) < 0.5, -1.0, 1.0); th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0] = zoom * flip; th[:, 1, 1] = zoom; th[:, 0, 2] = (1 - zoom) * (2 * r(n) - 1); th[:, 1, 2] = (1 - zoom) * (2 * r(n) - 1)
    u = F.grid_sample(u, F.affine_grid(th, (n, 3, H, W), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    k = (r(n) < 0.7).float().view(-1, 1, 1, 1); s = lambda a, c=1: 1 + k * a * (2 * r(n, c, 1, 1) - 1)
    u = u.clamp(1e-4, 1) ** s(0.35); u = u * s(0.35) * s(0.08, 3); m = u.mean((1, 2, 3), keepdim=True); u = (u - m) * s(0.25) + m + k * 0.015 * r(n, 1, 1, 1) * torch.randn_like(u)
    if opt["dark"]: j = torch.arange(0, n, round(1 / opt["dark"]), device=dev); u[j] = darken(u[j], GD)
    return ((u.clamp(0, 1) * 255).round() - MEAN) / STD


def loss_fn(p, t):
    e = 0.02; d = torch.log(p + e) - torch.log(t + e); near = torch.sigmoid((t - 0.45) / 0.05); w = 0.3 + 0.7 * (t > 0.06) + 2 * near; mean = lambda v, k: (v * k).sum((1, 2, 3)) / (k.sum((1, 2, 3)) + 50)
    l = (d.abs() * w).sum((1, 2, 3)) / w.sum((1, 2, 3)) + opt["scale"] * (mean(d, (t > 0.08).float()).abs() + 0.5 * mean(d, near).abs()); g = 0
    for k in (1, 2, 4, 8): v = d[..., ::k, ::k]; g = g + (v[..., 1:] - v[..., :-1]).abs().mean((1, 2, 3)) + (v[..., 1:, :] - v[..., :-1, :]).abs().mean((1, 2, 3))
    return (l + 0.5 * g).mean()


def score(*a):
    with torch.random.fork_rng(devices=[0] if dev == "cuda" else []): return _score(*a)     # scoring must not reset the order of the training pictures


@torch.no_grad()
def _score(m, noise, tag, seed=1):
    keep = (R.r, R.mode, R.noise); R.r, R.mode = {}, "see"; idx = torch.linspace(0, len(tr) - 1, opt["calib"]).long()
    g = torch.Generator(device=dev).manual_seed(7)
    for c in idx.split(16):
        x = full(tr[c.to(dev)])
        if opt["dark"]: x[7::8] = full_dark(tr[c[7::8].to(dev)], g)
        student(m, x)
    R.mode, R.noise = "on", noise; torch.manual_seed(seed); s = _errors(m, noise, tag, full)
    if opt["dark"]: s["dark"] = _errors(m, noise, tag + " DARK", lambda c: full_dark(c, g))
    R.r, R.mode, R.noise = keep; return s


@torch.no_grad()
def _errors(m, noise, tag, make):
    e, near, scale = [], [], []
    for c in va.split(16):
        x = make(c); t, p = teacher(x), student(m, x)
        for a, b in zip(p, t):
            k = b > 0.08
            if k.sum() < 500: continue
            r = b[k] / a[k].clamp(min=1e-3); e.append((r - 1).abs().median().item()); scale.append(abs(r.median().item() - 1)); k = b > 0.546
            if k.sum() > 500: near.append((b[k] / a[k].clamp(min=1e-3)).median().item())
    e = np.array(e) * 100; s = dict(over50=(e > 50).sum(), typical=np.median(e), p90=np.percentile(e, 90), worst=e.max(), scale=100 * np.median(scale), near=float(np.median(near)) if near else float("nan"))
    s = {k: round(float(v), 2) for k, v in s.items()}; say(f"VAL {tag:22s} noise {noise}: {s}"); return s


ref = E.load_reference(); m = E.HailoDP2S(ref, W, H).to(dev).eval(); ref = ref.to(dev).eval().requires_grad_(False); T0 = E.copy.deepcopy(m).requires_grad_(False)


@torch.no_grad()
def teacher(x):
    """The original weights, no rounding.  NOT ref(x): Apple's model takes a batch as frames of one video and lets them look at each other."""
    keep = R.mode; R.mode = "off"
    try: return student(T0, x)
    finally: R.mode = keep


with torch.no_grad():
    x = full(va[:4]); a = torch.cat([ref(v[None]) for v in x]); rel = lambda b: f"{((b - a).abs().median() / a.median()).item():.1e}"; say("same as the original, exact form:", rel(torch.cat([m(v[None]) for v in x])), " my batched form:", rel(student(m, x)))
    pick = torch.linspace(0, len(tr) - 1, min(64, opt["calib"])).long().to(dev)
    if "rot" in opt["rot"].split("+"): rotate(m, opt["seed"])                      # rot=rot or rot=rot+v: spread outliers before the rescaling
    if "rotn" in opt["rot"].split("+"): rotate(m, opt["seed"], True); say("largest norm offset", max(b.n1.bias.abs().max().item() for b in m.blocks))
    if "v" in opt["rot"].split("+"): rotate_v(m)
    smooth(m, full(tr[pick])); say("after rescaling:", rel(student(m, x)), " teacher in a batch:", rel(teacher(x)), " (Apple's own code in a batch:", rel(ref(x)) + ")")
    assert max(float(rel(teacher(x))), float(rel(student(m, x)))) < 5e-3, "teacher or student is not the original model"
    del ref
    if opt["start"]:
        sd = torch.load(opt["start"], map_location=dev, weights_only=True); miss = m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=False)
        assert not miss.unexpected_keys and all(k.endswith((".cos", ".sin", ".keep")) for k in miss.missing_keys), miss
if opt["wide"]: R.wide = re.compile(opt["wide"])
if opt["steps"] == 0:
    for n in (0.0, 0.3): score(m, n, "check only")
    sys.exit()
if opt["blame"]:
    sh, ns = map(int, opt["blame"].split("/")); R.r, R.mode = {}, "see"
    with torch.no_grad(): student(m, full(va[:2]))
    names = [n for n in R.r]; R.r, R.mode = {}, "off"; kind = lambda n: re.sub(r"^b\d+\.", "b.", n)
    jobs = [("nothing", "^$"), ("everything", "")] + [("kind " + k, "^" + re.escape(k).replace("b\\.", r"b\d+\.", 1) + "$") for k in dict.fromkeys(map(kind, names)) if k.startswith("b.")]
    jobs += [(f"block {i}", rf"^b{i}\.") for i in range(len(m.blocks))] + [("decoder", r"^(re|d|head|tap|in|patch)")] + [("one " + n, "^" + re.escape(n) + "$") for n in names]
    if opt["jobs"]:
        v = lambda q: q["typical"] + 0.5 * q["p90"]; tests = [(0.0, 1)] + [(0.3, k + 1) for k in range(opt["reps"])]; base = [score(m, *t[:1], "nothing", t[1]) for t in tests]
        for j, l in enumerate(open(opt["jobs"]).read().splitlines()):
            if j % ns != sh: continue
            n, w = l.split("\t"); R.wide = re.compile(w); q = [score(m, t[0], n, t[1]) for t in tests]; d = np.array([v(b) - v(a) for a, b in zip(q, base)])[1:]; mean = lambda k, z: np.mean([a[k] for a in z[1:]])
            say(f"GROUP {n} | gain {d.mean():5.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f} | with error: typical {mean('typical', base):.2f} -> {mean('typical', q):.2f}  p90 {mean('p90', base):.2f} -> {mean('p90', q):.2f}  scale {mean('scale', base):.2f} -> {mean('scale', q):.2f}  near {mean('near', base):.2f} -> {mean('near', q):.2f} | plain rounding {v(base[0]):.2f} -> {v(q[0]):.2f} | {sum(bool(R.wide.search(k)) for k in names)} spots")
        say("BLAME-END"); sys.exit()
    for j, (n, w) in enumerate(jobs):
        if j % ns != sh and j > 0: continue
        R.wide = re.compile(w); q = [score(m, v, n) for v in (0.0, 0.3)]; say(f"BLAME {sum(x['typical'] + 0.5 * x['p90'] for x in q):.2f} | {n} | {q[0]['typical']} {q[0]['p90']} {q[0]['near']} | {q[1]['typical']} {q[1]['p90']} {q[1]['near']}")
    say("BLAME-END"); sys.exit()
log = dict(opt=opt, before=[score(m, n, "before retraining") for n in (0.0, 0.3)], steps=[])
for n, p in m.named_parameters(): p.requires_grad_("turn" not in n)
enc = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith(("blocks", "cls", "reg.", "patch"))] + ([m.reg] if isinstance(m.reg, torch.nn.Parameter) else []); ids = {id(p) for p in enc}
enc = list({id(p): p for p in enc}.values()); dec = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]; say(sum(p.numel() for p in enc), "encoder and", sum(p.numel() for p in dec), "decoder numbers to train")
size = lambda p: p.detach().square().mean().sqrt().clamp(min=1e-9).item()
O = torch.optim.AdamW([dict(params=[p], lr=f * opt["lr"] * size(p)) for ps, f in ((enc, 1), (dec, 2)) for p in ps], weight_decay=0.0, betas=(0.9, 0.99), eps=1e-12); N = opt["steps"]
t0 = time.time(); done = lambda i: min(1, max(i / N, (time.time() - t0) / (opt["hours"] * 3600)))      # steps or time, whichever runs out first
S = torch.optim.lr_scheduler.LambdaLR(O, lambda i: min(1, (i + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done(i)))))
ema = E.copy.deepcopy(m).requires_grad_(False); R.r, R.mode = {}, "see"
with torch.no_grad(): student(m, full(tr[pick[:32]]))
R.mode, t0, best, tot, bad = "on", time.time(), None, 0.0, 0


def save(name, s):
    sd = {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items() if not k.endswith((".cos", ".sin", ".keep"))}
    torch.save(sd, f"{out}/{name}.tmp"); os.replace(f"{out}/{name}.tmp", f"{out}/{name}"); json.dump({**log, "score": s}, open(f"{out}/log.json", "w"), indent=1)


for i in range(N):
    R.noise = opt["noise"] * min(1, done(i) / 0.15); x = batch(opt["batch"])
    with torch.no_grad(): t = teacher(x)
    l = loss_fn(student(m, x), t); O.zero_grad(set_to_none=True); l.backward(); g = torch.nn.utils.clip_grad_norm_(enc + dec, 1.0)
    if torch.isfinite(g): O.step(); tot += l.item()
    else: bad += 1
    S.step(); k = min(0.998, (i + 1) / (i + 10))
    with torch.no_grad():
        for a, b in zip(ema.parameters(), m.parameters()): a.lerp_(b, 1 - k)
    if (i + 1) % opt["log"] == 0: say(f"step {i + 1}/{N} loss {tot / max(1, opt['log'] - bad):.4f} skipped {bad} {(time.time() - t0) / (i + 1):.3f} s/step, card {torch.cuda.max_memory_reserved() / 2 ** 30 if dev == 'cuda' else 0:.1f} GB"); tot, bad = 0.0, 0
    last = i + 1 == N or time.time() - t0 > opt["hours"] * 3600
    if (i + 1) % opt["val"] == 0 or last:
        s = [score(ema, n, f"step {i + 1}") for n in (0.0, 0.3)]; log["steps"].append((i + 1, s)); v = sum(k["typical"] + 0.5 * k["p90"] for q in s for k in (q, q.get("dark")) if k)
        if best is None or v < best: best = v; save("best.pt", s)
        save("last.pt", s)
    if last: break
R.mode = "off"
with torch.no_grad(): t = teacher(full(va)); p = torch.cat([student(ema, full(c)) for c in va.split(16)]); k = t > 0.08; say(f"without any rounding the retrained model differs from the original by {100 * ((t[k] / p[k].clamp(min=1e-3)) - 1).abs().median().item():.2f}% (typical pixel)")
say("DONE", out)
