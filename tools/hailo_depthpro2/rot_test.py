#!/usr/bin/env python3
"""Does spreading outliers (the idea of QuaRot / SpinQuant) or cutting them off (clipping) make the rounding hurt less?  Measured in my imitation of the chip.
Rotation: the running sum of the transformer, x (384 channels), is replaced by xQ, Q orthogonal with (1..1)Q = (1..1).  Such a Q keeps the mean and the size of
every token, so LayerNorm still gives the same result (rotated), and Q folds into the weights before and after: no new operation on the chip.
usage: rot_test.py <data.npz> <variant,variant,...> [retrained.pt]
variant = letters joined by +: base | rot (running sum) | v (values inside each attention head) | smooth (rescaling again, after the rotation) | clip (best cut per tensor)"""
import os, sys, copy, time
HERE = os.path.dirname(os.path.abspath(__file__)); data, variants = sys.argv[1], sys.argv[2].split(","); ck = sys.argv[3] if len(sys.argv) > 3 else None
sys.argv = ["qat.py", data, "/tmp/unused_rot_test_%d" % os.getpid(), "calib=256"]
src = open(os.path.join(HERE, "qat.py")).read().split("\nlog = dict(opt=opt")[0]; __file__ = os.path.join(HERE, "qat.py")
exec(compile(src, "qat.py", "exec"))                     # everything up to the training itself: model, teacher, rounding, scoring
os.rmdir(out)
if ck:
    sd = torch.load(ck, map_location=dev, weights_only=True); miss = m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=False)
    assert not miss.unexpected_keys and all(k.endswith((".cos", ".sin", ".keep")) for k in miss.missing_keys), miss


from rotate import rotate, rotate_v


CUT = [1, .9, .8, .7, .6, .5, .4, .3, .2]


class Clip(type(R)):
    """Second look at the calibration pictures: for each 8-bit tensor, the range (as a share of the full one) with the smallest squared rounding error."""
    def __call__(self, name, x, bits=8):
        if self.mode == "cut":
            if bits == 8 and "soft" not in name:
                lo, hi = self.r[name]; e = self.err.setdefault(name, torch.zeros(len(CUT), dtype=torch.float64))
                for j, s in enumerate(CUT):
                    st = ((hi - lo) * s / 255).clamp(min=1e-9); z = (-lo * s / st).round(); e[j] += ((x / st).round().clamp(-z, 255 - z) * st - x).square().sum().double()
            return x
        if self.mode == "on" and self.first:
            self.first = False
            self.mode, self.err = "cut", {}
            with torch.no_grad():
                for c in torch.linspace(0, len(tr) - 1, 64).long().split(16): student(cur, full(tr[c]))
            for k, e in self.err.items(): s = CUT[int(e.argmin())]; self.r[k] = tuple(v * s for v in self.r[k]); self.used.append(s)
            self.mode = "on"
        return super().__call__(name, x, bits)


def spiky(m):                                             # how far the largest value stands out: largest / typical size, for the 8-bit inputs of the layers
    seen = {}; r0 = R.__class__.__call__
    def see(self, name, x, bits=8): seen[name] = max(seen.get(name, 0), (x.abs().amax() / x.square().mean().sqrt().clamp(min=1e-9)).item()); return x
    R.__class__.__call__ = see
    with torch.no_grad(): student(m, full(va[::6]))
    R.__class__.__call__ = r0; g = lambda s: np.median([v for k, v in seen.items() if s(k)])
    return f"largest/typical: layer inputs {g(lambda k: k.endswith(('n1t', 'n2t'))):.1f}, values {g(lambda k: k.endswith('.v')):.1f}, attention out {g(lambda k: k.endswith('.o')):.1f}, whole model {g(lambda k: True):.1f}"


x = full(va[:4]); start = m; R0 = R
with torch.no_grad(): a = student(start, x)
for name in variants:
    cur = copy.deepcopy(start); part = name.split("+"); t0 = time.time(); R = R0
    if "rot" in part: rotate(cur)
    if "v" in part: rotate_v(cur)
    if "smooth" in part: smooth(cur, full(tr[pick[::2]]))
    with torch.no_grad(): b = student(cur, x)
    same = ((b - a).abs().median() / a.median()).item(); assert same < 2e-3, f"{name}: the change altered the model itself ({same:.1e})"
    sp = spiky(cur)
    for noise in (0.0, 0.3):
        if "clip" in part: R = Clip(); R.first, R.used = True, []
        score(cur, noise, name)
    say(f"INFO {name}: unrounded output unchanged to {same:.0e}; {sp}" + (f"; cut: {np.mean(np.array(R.used) < 1) * 100:.0f}% of tensors, median share {np.median(R.used)}" if "clip" in part else "") + f"; {time.time() - t0:.0f} s")
say("ROT-END")
