"""The CPU side of the split RAFT-Stereo (numpy only, runs on the Pi): correlation volume, its lookup, softmax upsampling."""
import numpy as np


def corr_pyramid(f1, f2, levels=4):
    """f1, f2: (256,H,W) float32 -> list of (H,W,W2/2^i)"""
    d = f1.shape[0]; c = np.einsum("dhw,dhv->hwv", f1, f2, optimize=True) / np.sqrt(np.float32(d)); out = [c.astype(np.float32)]
    for _ in range(levels - 1):
        c = 0.5 * (c[..., 0:c.shape[-1] // 2 * 2:2] + c[..., 1:c.shape[-1] // 2 * 2:2]); out.append(c)
    return out


def lookup(pyr, x, r=4):
    """x: (H,W) current x position in the right image of every left pixel (1/8 scale). -> (4*(2r+1),H,W). Zero outside the image (grid_sample zeros padding)."""
    H, W = x.shape; outs = []; dx = np.arange(-r, r + 1, dtype=np.float32)
    for i, c in enumerate(pyr):
        w2 = c.shape[-1]; p = x[..., None] / (2 ** i) + dx                     # (H,W,9)
        p0 = np.floor(p); fr = (p - p0).astype(np.float32); i0 = p0.astype(np.int64); i1 = i0 + 1
        v0 = np.take_along_axis(c, np.clip(i0, 0, w2 - 1), axis=2) * ((i0 >= 0) & (i0 < w2)); v1 = np.take_along_axis(c, np.clip(i1, 0, w2 - 1), axis=2) * ((i1 >= 0) & (i1 < w2))
        outs.append(((1 - fr) * v0 + fr * v1).transpose(2, 0, 1))
    return np.concatenate(outs, 0).astype(np.float32)


def upsample(flow, mask, factor=8):
    """flow: (H,W) (x flow at 1/8), mask: (144,H,W) -> (H*8, W*8), convex combination of the 3x3 neighbours."""
    H, W = flow.shape; m = mask.reshape(9, factor, factor, H, W); m = np.exp(m - m.max(0, keepdims=True)); m /= m.sum(0, keepdims=True)
    fp = np.pad(factor * flow, 1); nb = np.stack([fp[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], 0)       # (9,H,W), same order as F.unfold
    up = (m * nb[:, None, None]).sum(0)                                         # (f,f,H,W)
    return up.transpose(2, 0, 3, 1).reshape(H * factor, W * factor)




def lookup_fast(pyr, x, r=4):
    """Same result as lookup(), cheaper: all 9 taps of a window share one fractional part, so gather 10 neighbours once and blend."""
    H, W = x.shape; outs = []; k = np.arange(2 * r + 2, dtype=np.int64)
    for i, c in enumerate(pyr):
        w2 = c.shape[-1]; cp = np.pad(c, ((0, 0), (0, 0), (r + 1, r + 2))); p = x / np.float32(2 ** i); p0 = np.floor(p); fr = (p - p0).astype(np.float32)[..., None]
        idx = np.clip(p0.astype(np.int64)[..., None] + k + 1, 0, w2 + 2 * r + 2)          # window start = p0 - r, shifted by the (r+1) zero padding
        v = np.take_along_axis(cp, idx, axis=2); outs.append(((1 - fr) * v[..., :-1] + fr * v[..., 1:]).transpose(2, 0, 1))
    return np.concatenate(outs, 0).astype(np.float32)


def upsample_fast(flow, mask, factor=8):
    """Same result as upsample(), laid out for speed: mask (H,W,576) as the chip gives it (channels last), float32 throughout, softmax over the 9 neighbours done in place."""
    H, W = flow.shape; m = mask.reshape(H, W, 9, factor * factor)                # channel = neighbour*64 + (dy*8+dx)
    m = np.exp(m - m.max(2, keepdims=True), dtype=np.float32); m /= m.sum(2, keepdims=True)
    fp = np.pad(factor * flow.astype(np.float32), 1); nb = np.stack([fp[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], 2)      # (H,W,9)
    up = np.einsum("hwnk,hwn->hwk", m, nb, optimize=True)                         # (H,W,64)
    return up.reshape(H, W, factor, factor).transpose(0, 2, 1, 3).reshape(H * factor, W * factor)
