"""Spread outliers with rotations that fold into the weights (idea of QuaRot / SpinQuant); see rot_test.py for the measurement.
rotate: the running sum of the transformer, Q keeps (1..1), so LayerNorm still works.  rotate_v: the values inside each attention head."""
import torch


def spin(n, seed, keep_ones=True):
    g = torch.Generator().manual_seed(seed); a = torch.randn(n, n, generator=g, dtype=torch.float64)
    if not keep_ones: return torch.linalg.qr(a)[0]
    b = torch.randn(n, n, generator=g, dtype=torch.float64); b[:, 0] = 1; U = torch.linalg.qr(b)[0]; D = torch.eye(n, dtype=torch.float64); D[1:, 1:] = torch.linalg.qr(a[1:, 1:])[0]; return U @ D @ U.t()


@torch.no_grad()
def rotate(m, seed=0, in_norm=False):
    """in_norm: keep the q, k, v offset inside the LayerNorm, so the graph stays the original one (as extra q, k, v offsets Hailo makes 24 more layers of it: 14.2 instead of 15.5 frames/s).  Not in block 0: some of its gains are almost 0, the offset would be 1690 next to values of about 1"""
    Q = spin(m.blocks[0].c, seed).to(m.patch.weight.device); f = lambda new, p: p.copy_(new.to(p.dtype)); D = lambda p: p.double()
    w = m.patch.weight; f(torch.einsum("oihw,op->pihw", D(w), Q), w); f(D(m.patch.bias) @ Q, m.patch.bias); f(D(m.cls) @ Q, m.cls); f(D(m.reg) @ Q, m.reg)
    for b in m.blocks:
        for ln, ls in ((b.n1, (b.q, b.k, b.v)), (b.n2, (b.mlp.fc1,))):
            stay = in_norm and any(l.bias is None for l in ls) and (D(ln.bias) / D(ln.weight)).abs().max() < 100; beta = (D(ln.bias) / D(ln.weight)) @ Q if stay else torch.zeros_like(D(ln.bias))
            for l in ls:
                add = D(l.weight) @ D(ln.bias); f(D(l.weight) * D(ln.weight)[None] @ Q, l.weight)
                if stay: continue
                if l.bias is None: l.bias = torch.nn.Parameter(add.float())
                else: f(D(l.bias) + add, l.bias)
            ln.weight.fill_(1); f(beta, ln.bias)
        for l in (b.proj, b.mlp.fc2): f(Q.t() @ D(l.weight), l.weight); f(D(l.bias) @ Q, l.bias)
    for l in m.reassemble:
        c = next(k for k in l.modules() if isinstance(k, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))); assert isinstance(c, torch.nn.Conv2d) and c.groups == 1
        f(torch.einsum("oihw,ip->ophw", D(c.weight), Q), c.weight)


@torch.no_grad()
def rotate_v(m, seed=1):
    for i, b in enumerate(m.blocks):
        Q = torch.block_diag(*[spin(b.d, seed + 100 * i + h, False) for h in range(b.heads)]).to(b.v.weight.device); f = lambda new, p: p.copy_(new.to(p.dtype)); D = lambda p: p.double()
        f(Q.t() @ D(b.v.weight), b.v.weight)
        if b.v.bias is not None: f(D(b.v.bias) @ Q, b.v.bias)
        f(D(b.proj.weight) @ Q, b.proj.weight)
