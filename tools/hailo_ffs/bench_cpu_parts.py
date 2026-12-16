"""How long would the parts of Fast-FoundationStereo that cannot run on the Hailo take on the Pi's own CPU (numpy)?  Real shapes (448x672 picture, 1/4 size maps 112x168, 24 disparity steps = 96 px), random numbers."""
import time, numpy as np
H, W, C, D, V = 112, 168, 224, 24, 28
rng = np.random.default_rng(0)
def T(f, n=5):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1000
fl = rng.standard_normal((H, W, C), dtype=np.float32); fr = rng.standard_normal((H, W, C), dtype=np.float32)
# 1) correlation of left and right features, only the band of 24+ columns that can matter
def band_corr():
    out = np.empty((H, W, D), np.float32)
    for d in range(D):
        out[:, d:, d] = np.einsum("hwc,hwc->hw", fl[:, d:], fr[:, :W - d]) if False else (fl[:, d:] * fr[:, :W - d]).sum(-1)
    return out
print(f"band correlation (24 shifts): {T(band_corr, 2):.0f} ms")
def band_mm():
    out = np.empty((H, W, D), np.float32)
    for y in range(H):
        full = fl[y] @ fr[y].T
        for d in range(D): out[y, d:, d] = np.diagonal(full, -d)[: W - d]
    return out
print(f"full per-row matmul + diagonals: {T(band_mm, 2):.0f} ms")
# 2) the lookup done in every one of the 8 refinement steps: for every pixel, 2 levels x 9 neighbours of the 28-channel volume around the current disparity
vol = rng.standard_normal((H, W, D + 10, V), dtype=np.float32)          # volume padded 5 on each side, channel last
disp = rng.uniform(1, 20, (H, W)).astype(np.float32)
hh, ww = np.mgrid[0:H, 0:W]
def lookup(vol=vol):
    f = np.floor(disp).astype(np.int32); a = (disp - f)[..., None, None]
    idx = (f + 5 - 4)[..., None] + np.arange(10)                         # 10 consecutive taps cover 9 interpolated positions
    s = vol[hh[..., None], ww[..., None], idx]                          # (H,W,10,V)
    return s[:, :, :-1] * (1 - a) + s[:, :, 1:] * a                       # (H,W,9,V)
print(f"one lookup level 1, float32: {T(lookup):.0f} ms")
vol16 = vol.astype(np.float16)
print(f"one lookup level 1, float16 storage: {T(lambda: lookup(vol16).astype(np.float32)):.0f} ms")
