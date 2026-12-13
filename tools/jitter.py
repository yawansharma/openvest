"""Depth-map temporal noise of a cached run: median |change| of disparity-like (1/depth) between consecutive frames, and share of valid pixels.
Usage: python3 -I tools/jitter.py captures/walks/*/ -- compares depth_cache.npz with depth_cache_<tag>.npz when TAG is given."""
import sys, os, numpy as np
tag = os.environ.get("TAG", "")
def stat(path):
    z = np.load(path)["depth"].astype(np.float32)[:, 80:, :]
    inv = 1.0 / z; inv[~np.isfinite(inv)] = np.nan
    both = np.isfinite(inv[1:]) & np.isfinite(inv[:-1])
    dd = np.abs(inv[1:] - inv[:-1]); dd = np.where(both, dd, np.nan)
    f = np.nanmedian(np.nanmedian(dd.reshape(len(dd), -1), axis=1)); fl = np.nanmean(np.nanmean(dd.reshape(len(dd), -1) > 0.15, axis=1))
    return f, fl, float(np.isfinite(inv).mean())
for d in sys.argv[1:]:
    a = stat(os.path.join(d, "depth_cache.npz")); line = os.path.basename(d.rstrip("/"))[:15] + "  base: med|d(1/z)| %.3f  >0.15/m: %.3f  valid %.2f" % a
    if tag: b = stat(os.path.join(d, "depth_cache_%s.npz" % tag)); line += "   | %s: %.3f %.3f %.2f" % ((tag,) + b)
    print(line)
