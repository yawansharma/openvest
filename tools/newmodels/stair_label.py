"""Per-frame "staircase in view / not" with NO neural network: hand-made picture + depth features and a tiny logistic regression (numpy).
usage:  stair_label.py feat            compute features for all stair walks -> captures/stairs_labels/feat_<walk>.npz   (a few minutes on the Pi)
        stair_label.py eval            leave-one-walk-out scores for several feature sets, writes captures/stairs_labels/results.json
Features (all from the rectified left picture and the disparity map of the same frame):
 PICTURE (CLAHE grey, lower 80 % of the image)
   h_dom      share of edge energy that is horizontal (stair nosings are horizontal lines)
   n_peaks    number of regularly spaced peaks in the row-profile of horizontal-edge energy;  acf   strength of the periodicity of that profile
   n_hrows    distinct near-horizontal Hough line rows;  n_diag   long diagonal lines (handrails, stringers)
 DEPTH (disparity, centre columns)
   n_edges    horizontal step edges: rows where many columns jump in disparity vs 3 rows above (risers)
   edge_frac  mean share of columns jumping;  plane_inl  share of lower-image points on ONE plane (flat floor ~ high);  bot_logz / bot_valid  depth of the bottom rows (floor missing = far)
   rise / below / risers  from the v-disparity cue in stair_detect.py
Honest limits: no independent ground truth (labels are the assistant's by-eye labels), 8 walks, thresholds/weights learned on 7 walks and tested on the 8th."""
import os, sys, json, warnings, numpy as np, cv2
warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stair_detect as SD
from nav.depth import StereoDepth
from nav.floor import fit_ground
WALKS = os.path.join(ROOT, "captures", "walks"); DEP = os.path.join(ROOT, "captures", "stairs_depth"); OUT = os.path.join(ROOT, "captures", "stairs_labels")
PIC = ["h_dom", "n_peaks", "acf", "n_hrows", "n_diag"]; DEPF = ["n_edges", "edge_frac", "plane_inl", "bot_logz", "bot_valid", "rise", "below", "risers"]
cv2.setNumThreads(2)


def picture_feats(l_bgr, clahe):
    g = clahe.apply(cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY)); g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32); y0 = 98
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))[y0:]; gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))[y0:]
    h_dom = float(gy.sum() / (gy.sum() + gx.sum() + 1e-6))
    P = gy[:, 80:576].mean(1); P = np.convolve(P, np.ones(5) / 5, "same"); P = P - np.convolve(P, np.ones(51) / 51, "same"); sd = float(P.std()) + 1e-6
    pk = [i for i in range(6, len(P) - 6) if P[i] == P[i - 6:i + 7].max() and P[i] > 0.5 * sd]
    keep = []
    for i in pk:
        if not keep or i - keep[-1] >= 8: keep.append(i)
    n_peaks = len(keep); Pn = (P - P.mean()) / sd; ac = np.correlate(Pn, Pn, "full")[len(Pn) - 1:] / len(Pn); acf = float(ac[10:80].max())
    e = cv2.Canny(g.astype(np.uint8), 40, 120)[y0:]; L = cv2.HoughLinesP(e, 1, np.pi / 180, 40, minLineLength=80, maxLineGap=10); rows = []; nd = 0
    if L is not None:
        for x1, y1, x2, y2 in L[:, 0]:
            a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))); a = min(a, 180 - a)
            if a < 20: rows.append((y1 + y2) / 2)
            elif 25 < a < 65: nd += 1
    rows.sort(); n_hrows = 0; last = -99
    for r in rows:
        if r - last > 5: n_hrows += 1; last = r
    return [h_dom, n_peaks, acf, n_hrows, nd]


def fit_ground_fast(depth, sd, rows=(0.55, 1.0), max_z=4.0, n_pts=2500, hyp=100, thresh=0.04, seed=0):
    """Real-time version of nav.floor.fit_ground: same plane model, but RANSAC runs on a random sample of the floor points with all hypotheses scored in one matrix product.  Returns inlier_frac only (what the labeler uses)."""
    h, w = depth.shape; r0, r1 = int(rows[0] * h), int(rows[1] * h); z = depth[r0:r1]; v, u = np.nonzero(np.isfinite(z) & (z < max_z) & (z > 0.3))
    if len(z[v, u]) < 400: return None
    rng = np.random.default_rng(seed)
    if len(v) > n_pts: k = rng.choice(len(v), n_pts, replace=False); v, u = v[k], u[k]
    zz = z[v, u]; P = np.stack([(u - sd.cx) / sd.f * zz, (v + r0 - sd.cy) / sd.f * zz, zz], 1).astype(np.float32)
    T = P[rng.integers(0, len(P), (hyp, 3))]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nn = np.linalg.norm(N, axis=1); g = nn > 1e-6; N = N[g] / nn[g, None]; N[N[:, 1] < 0] *= -1
    if len(N) == 0: return None
    Dd = np.einsum("ij,ij->i", N, T[g][:, 0]); cnt = (np.abs(P @ N.T - Dd) < thresh).sum(0); fr = cnt.max() / len(P)
    return None if fr < 0.25 else {"inlier_frac": float(fr)}


def depth_feats(disp, sd):
    D = SD.prep(disp); c0, c1 = 100, 556; sub = D[:, c0:c1]; ys = np.arange(100, 489)
    d3 = sub[ys + 3] - sub[ys]; ok = np.isfinite(d3); jump = (np.abs(d3) > 0.8) & ok; frac = jump.sum(1) / np.maximum(ok.sum(1), 1); frac[ok.sum(1) < 60] = 0
    fs = np.convolve(frac, np.ones(5) / 5, "same"); pk = [i for i in range(5, len(fs) - 5) if fs[i] == fs[i - 5:i + 6].max() and fs[i] > 0.25]; keep = []
    for i in pk:
        if not keep or i - keep[-1] >= 8: keep.append(i)
    depth = np.full((492, 656), np.nan, np.float32); depth[np.isfinite(D)] = sd.f * sd.B / D[np.isfinite(D)]
    m = fit_ground_fast(depth, sd); pl = 0.0 if m is None else m["inlier_frac"]
    b = depth[SD.BOT:, c0:c1]; bv = float(np.isfinite(b).mean()); bz = float(np.log(np.nanmedian(b))) if bv > 0.05 else np.log(30.0)
    v = SD.vdisp_cue(D)
    return [len(keep), float(frac.mean()), float(pl), bz, bv, v["rise_frac"], v["below_frac"], v["risers"]]


def img_dir(w):
    t = os.path.join(ROOT, "captures", "stairs_trim", w); return t if os.path.isdir(t) else os.path.join(WALKS, w)


def compute_features(only=None):
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)); labels = json.load(open(os.path.join(OUT, "hand_labels.json")))["walks"]
    for w in sorted(labels):
        if only and w not in only: continue
        srcs = [s for s in ("hailo", "ffs") if os.path.exists(f"{DEP}/{w}_{s}.npz")]; pf = []; df = {s: [] for s in srcs}; z = {s: np.load(f"{DEP}/{w}_{s}.npz") for s in srcs}; n = len(labels[w]); d = img_dir(w)
        for k in range(n):
            i = k + 1; l, _ = sd.rectify(cv2.imread(f"{d}/left/{i:06d}.jpg"), cv2.imread(f"{d}/right/{i:06d}.jpg")); pf.append(picture_feats(l, clahe))
            for s in srcs: assert int(z[s]["ids"][k]) == i; df[s].append(depth_feats(z[s]["disp"][k], sd))
        np.savez(f"{OUT}/feat_{w}.npz", pic=np.array(pf, np.float32), y=np.array(labels[w]), **{s: np.array(df[s], np.float32) for s in srcs}); print("features", w[9:], n, "depth sources:", srcs, flush=True)


def fit_logreg(X, y, l2=1.0, it=400):
    mu, sg = X.mean(0), X.std(0) + 1e-6; Z = np.c_[np.ones(len(X)), (X - mu) / sg]; w = np.zeros(Z.shape[1]); pw = 0.5 * len(y) / max(1, y.sum()); nw = 0.5 * len(y) / max(1, (1 - y).sum()); sw = np.where(y == 1, pw, nw)   # class-balanced
    for _ in range(it):                                                    # Newton / IRLS steps
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (sw * (p - y)) + l2 * np.r_[0, w[1:]]; Hs = (Z * (sw * p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)]) + 1e-6 * np.eye(len(w))
        w = w - np.linalg.solve(Hs, g)
    return mu, sg, w


def predict(m, X):
    mu, sg, w = m; return 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(X)), (X - mu) / sg] @ w, -30, 30)))


def smooth(p, n=5):
    h = n // 2; return np.array([np.median(p[max(0, i - h):i + h + 1]) for i in range(len(p))])


def scores(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn); return dict(tp=tp, fp=fp, fn=fn, tn=tn, acc=(tp + tn) / max(1, tp + fp + fn + tn), prec=pr, rec=rc, f1=2 * pr * rc / max(1e-9, pr + rc))


def load_all():
    walks = sorted(f[5:-4] for f in os.listdir(OUT) if f.startswith("feat_")); return walks, {w: np.load(f"{OUT}/feat_{w}.npz") for w in walks}


def evaluate():
    walks, F = load_all(); sets = {"picture only": ("pic",), "depth only (Hailo RAFT)": ("hailo",), "depth only (Fast-FoundationStereo)": ("ffs",), "picture + depth (Hailo RAFT)": ("pic", "hailo"), "picture + depth (Fast-FoundationStereo)": ("pic", "ffs")}; res = {}
    for name, parts in sets.items():
        X = {w: np.hstack([F[w][p] for p in parts]) for w in walks}; Y = {w: F[w]["y"] for w in walks}; per = {}; allp = {w: np.zeros(len(Y[w])) for w in walks}
        for t in walks:                                                    # leave one WALK out: train on the other 7, label the 8th
            tr = [w for w in walks if w != t]; Xt = np.vstack([X[w][Y[w] >= 0] for w in tr]); yt = np.concatenate([Y[w][Y[w] >= 0] for w in tr]).astype(float)
            allp[t] = predict(fit_logreg(Xt, yt), X[t])
        pooled = {"raw": ([], []), "smoothed": ([], [])}
        for w in walks:
            ok = Y[w] >= 0; r = (allp[w] > 0.5).astype(int); s = (smooth(allp[w]) > 0.5).astype(int); per[w] = dict(raw=scores(Y[w][ok], r[ok]), smoothed=scores(Y[w][ok], s[ok]), pred=s.tolist(), prob=[round(float(x), 3) for x in allp[w]])
            pooled["raw"][0].append(Y[w][ok]); pooled["raw"][1].append(r[ok]); pooled["smoothed"][0].append(Y[w][ok]); pooled["smoothed"][1].append(s[ok])
        res[name] = dict(per_walk=per, pooled={k: scores(np.concatenate(a), np.concatenate(b)) for k, (a, b) in pooled.items()})
        p = res[name]["pooled"]["smoothed"]; r0 = res[name]["pooled"]["raw"]; print(f"{name:42s} per-frame acc {r0['acc']:.0%}  F1 {r0['f1']:.2f} | after 5-frame median: acc {p['acc']:.0%}  precision {p['prec']:.0%}  recall {p['rec']:.0%}  F1 {p['f1']:.2f}  (tp {p['tp']} fp {p['fp']} fn {p['fn']} tn {p['tn']})")
    json.dump(res, open(f"{OUT}/results.json", "w")); return res


SETS = {"picture only": ("pic",), "depth only (Hailo RAFT)": ("hailo",), "depth only (Fast-FoundationStereo)": ("ffs",), "picture + depth (Hailo RAFT)": ("pic", "hailo"), "picture + depth (Fast-FoundationStereo)": ("pic", "ffs")}
NEW = "20261220_"


def evaluate_all():
    """(1) HOLD-OUT: train on the dim-light walks of 2026-12-19, label the three bright-light walks of 2026-12-20 (never seen).  (2) leave-one-walk-out over all walks that have the features."""
    walks, F = load_all(); out = {}
    for name, parts in SETS.items():
        have = [w for w in walks if all(p in F[w].files for p in parts)]; X = {w: np.hstack([F[w][p] for p in parts]) for w in have}; Y = {w: F[w]["y"] for w in have}
        tr = [w for w in have if not w.startswith(NEW)]; te = [w for w in have if w.startswith(NEW)]; rec = {}
        def train(ws): return fit_logreg(np.vstack([X[w][Y[w] >= 0] for w in ws]), np.concatenate([Y[w][Y[w] >= 0] for w in ws]).astype(float))
        if te and tr:
            m = train(tr); a, b, per = [], [], {}
            for w in te:
                pr = predict(m, X[w]); sm = (smooth(pr) > 0.5).astype(int); ok = Y[w] >= 0; per[w] = dict(prob=[round(float(x), 3) for x in pr], pred=sm.tolist(), smoothed=scores(Y[w][ok], sm[ok])); a.append(Y[w][ok]); b.append(sm[ok])
            rec["holdout"] = dict(per_walk=per, pooled=scores(np.concatenate(a), np.concatenate(b)), train=[w[9:] for w in tr], test=[w[9:] for w in te])
        a, b, per = [], [], {}
        for t in have:
            if len(have) < 3: break
            pr = predict(train([w for w in have if w != t]), X[t]); sm = (smooth(pr) > 0.5).astype(int); ok = Y[t] >= 0; per[t] = dict(prob=[round(float(x), 3) for x in pr], pred=sm.tolist(), smoothed=scores(Y[t][ok], sm[ok])); a.append(Y[t][ok]); b.append(sm[ok])
        if per: rec["lowo"] = dict(per_walk=per, pooled=scores(np.concatenate(a), np.concatenate(b)), n_walks=len(have))
        out[name] = rec; h = rec.get("holdout"); l = rec.get("lowo")
        print(f"{name:42s} | HOLD-OUT bright walks: " + (f"acc {h['pooled']['acc']:.0%} prec {h['pooled']['prec']:.0%} rec {h['pooled']['rec']:.0%} F1 {h['pooled']['f1']:.2f}" if h else "n/a (features missing)") + " | leave-one-walk-out (" + (f"{l['n_walks']} walks): acc {l['pooled']['acc']:.0%} F1 {l['pooled']['f1']:.2f}" if l else "n/a)"))
    json.dump(out, open(f"{OUT}/results_all.json", "w")); return out


if __name__ == "__main__":
    if sys.argv[1] == "feat": compute_features(sys.argv[2:] or None)
    else: {"eval": evaluate, "evalall": evaluate_all}[sys.argv[1]]()
