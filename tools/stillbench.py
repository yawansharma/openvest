"""Jitter benchmark for a clip where the camera is (nearly) still. A slow pan is cancelled by shifting every map back to frame 0 (phase correlation).
Reports, per method: temporal std of disparity (px) overall / within ~3 m, valid<->invalid flip rate, std of nearest-ahead distance.
Usage: python3 -I tools/stillbench.py captures/walks/<clip> [--rel]"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth, TemporalFilter

def load(d, n=None):
    fs = sorted(os.listdir(d + "/left"))[:n]
    return [(cv2.imread(f"{d}/left/{f}"), cv2.imread(f"{d}/right/{f}")) for f in fs]

def raw_disp(sd, L, R):
    l, r = sd.rectify(L, R)
    gl = cv2.cvtColor(l[sd.y0:sd.y1], cv2.COLOR_BGR2GRAY); gr = cv2.cvtColor(r[sd.y0:sd.y1], cv2.COLOR_BGR2GRAY)
    if sd.photo != 'none': gr = sd.equalise(gl, gr)
    H, ov = gl.shape[0], sd.overlap; mid = H // 2
    top = sd.pool.submit(sd.sgbm[0].compute, gl[:mid + ov], gr[:mid + ov]); bot = sd.sgbm[1].compute(gl[mid - ov:], gr[mid - ov:])
    d = np.vstack([top.result()[:mid], bot[ov:]]).astype(np.float32) / 16.0
    d[d <= 1.0] = np.nan; d[d >= sd.max_disp - 3.0] = np.nan
    return d, l

def metrics(name, D, ahead=None):
    """D: list of registered disparity maps (NaN = unknown)"""
    A = np.stack(D); valid = np.isfinite(A)
    flips = (valid[1:] != valid[:-1]).mean()
    allv = valid.mean(0) > 0.8
    sd_all = np.nanstd(np.where(allv, A, np.nan), axis=0)
    near = allv & (np.nanmedian(A, axis=0) > 18)             # ~ closer than 3 m at f*B = 32 px*m
    out = dict(method=name, valid=float(valid.mean()), flip=float(flips),
               std_all=float(np.nanmedian(sd_all[allv])) if allv.any() else None, std_near=float(np.nanmedian(sd_all[near])) if near.any() else None,
               px_gt1=float((sd_all[allv] > 1.0).mean()) if allv.any() else None)
    return out

def main(d, use_rel):
    sd = StereoDepth(rows=(0.12, 1.0)); sd.tf = None
    frames = load(d); raws, shifts = [], [(0.0, 0.0)]; prevg = None; lefts = []
    for L, R in frames:
        disp, l = raw_disp(sd, L, R); g = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY).astype(np.float32); lefts.append(l)
        if prevg is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prevg, g); (bx, by), _ = cv2.phaseCorrelate(g, g)      # phaseCorrelate has a constant ~0.5 px bias even for identical images: subtract it
            dx, dy = dx - bx, dy - by
            shifts.append((shifts[-1][0] + (dx if abs(dx) > 0.15 else 0.0), shifts[-1][1] + (dy if abs(dy) > 0.15 else 0.0)))      # ignore sub-noise steps
        prevg = g; raws.append(disp)
    def reg(maps, order=cv2.INTER_NEAREST):
        out = []
        for m, (sx, sy) in zip(maps, shifts):
            M = np.float32([[1, 0, -sx], [0, 1, -sy]]); ok = np.isfinite(m).astype(np.uint8)
            w = cv2.warpAffine(np.nan_to_num(m, nan=0.0).astype(np.float32), M, (m.shape[1], m.shape[0]), flags=order)
            v = cv2.warpAffine(ok, M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)       # validity warped separately (values may be negative)
            out.append(np.where(v > 0, w, np.nan))
        return out
    res = [metrics("raw SGBM", reg(raws))]
    tf = TemporalFilter(); res.append(metrics("current temporal filter", reg([tf.update(m) for m in raws])))
    if use_rel:
        rel = np.load(d + "/rel_cache.npz")["rel"].astype(np.float32)
        # neural net alone: ONE affine scale for the whole clip (fit on the median stereo)
        regd = reg(raws); med = np.nanmedian(np.stack(regd), 0)
        r0 = cv2.resize(np.mean(rel, 0), sd.size)[sd.y0:sd.y1]; m = np.isfinite(med)
        a, b = np.polyfit(r0[m][::50], med[m][::50], 1)
        res.append(metrics("neural net alone (fixed scale)", reg([np.where(np.ones_like(raws[0], bool), a * cv2.resize(x, sd.size)[sd.y0:sd.y1] + b, np.nan) for x in rel])))
        sd2 = StereoDepth(rows=(0.12, 1.0)); sd2.tf = TemporalFilter(); fused = []
        for i, m in enumerate(raws):
            f, _ = sd2.fuse(m.copy(), rel[i]); fused.append(sd2.tf.update(f))
        res.append(metrics("fusion v6 + temporal filter", reg(fused)))
    for r in res: print("%-34s valid %.2f  flip %.3f  std(all) %.2f px  std(<3m) %s px  >1px %.1f%%" % (r["method"], r["valid"], r["flip"], r["std_all"] or 0, ("%.2f" % r["std_near"]) if r["std_near"] else "-", 100 * (r["px_gt1"] or 0)))
    print("pan removed:", np.round(shifts[-1], 1), "px")

if __name__ == "__main__": main(sys.argv[1], "--rel" in sys.argv)
