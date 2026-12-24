"""Retrain the live staircase model on ALL labelled walks (picture + Hailo-depth features), report leave-one-walk-out, write nav/stairs_model.json."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stair_label as S
ROOT = S.ROOT; walks, F = S.load_all()
def is_up(w):
    if "upstairs" in w: return 1
    if "downstairs" in w: return 0
    return 1 if json.load(open(f"{ROOT}/captures/stairs_trim/{w}/meta.json"))["scenario"] == "stairs_up" else 0
X = {w: np.hstack([F[w]["pic"], F[w]["hailo"]]) for w in walks}; Y = {w: F[w]["y"] for w in walks}; U = {w: is_up(w) for w in walks}
print(len(walks), "walks,", X[walks[0]].shape[1], "features")
def stack(ws, f): return np.vstack([X[w][f(w)] for w in ws]), np.concatenate([np.full(f(w).sum(), 0) for w in ws])
# leave-one-walk-out
tot = dict(tp=0, fp=0, fn=0, tn=0); dirhit = 0; dirn = 0; per = {}
for t in walks:
    tr = [w for w in walks if w != t]
    Xt = np.vstack([X[w][Y[w] >= 0] for w in tr]); yt = np.concatenate([Y[w][Y[w] >= 0] for w in tr]).astype(float)
    p = S.smooth(S.predict(S.fit_logreg(Xt, yt), X[t])); ok = Y[t] >= 0; sc = S.scores(Y[t][ok], (p[ok] > .5).astype(int)); per[t] = sc
    for k in tot: tot[k] += sc[k]
    Xd = np.vstack([X[w][Y[w] == 1] for w in tr]); yd = np.concatenate([np.full((Y[w] == 1).sum(), U[w]) for w in tr]).astype(float)
    pu = S.predict(S.fit_logreg(Xd, yd), X[t][(Y[t] == 1)]); dirhit += int(((pu > .5) == U[t]).sum()); dirn += len(pu)
    print(f"  hold out {t[9:]:26s} acc {sc['acc']:.0%} prec {sc['prec']:.0%} rec {sc['rec']:.0%}  (tp {sc['tp']} fp {sc['fp']} fn {sc['fn']} tn {sc['tn']})")
a = tot["tp"] + tot["tn"]; n = sum(tot.values()); pr = tot["tp"] / max(1, tot["tp"] + tot["fp"]); rc = tot["tp"] / max(1, tot["tp"] + tot["fn"])
print(f"LEAVE-ONE-WALK-OUT pooled: acc {a/n:.0%} precision {pr:.0%} recall {rc:.0%} | direction right on {dirhit/dirn:.0%} of true-stair frames")
json.dump(dict(per=per, pooled=tot, dir_acc=dirhit / dirn), open(f"{ROOT}/captures/stairs_labels/results_final_loo.json", "w"))
# final fit on everything
Xa = np.vstack([X[w][Y[w] >= 0] for w in walks]); ya = np.concatenate([Y[w][Y[w] >= 0] for w in walks]).astype(float)
Xd = np.vstack([X[w][Y[w] == 1] for w in walks]); yd = np.concatenate([np.full((Y[w] == 1).sum(), U[w]) for w in walks]).astype(float)
ms, md = S.fit_logreg(Xa, ya), S.fit_logreg(Xd, yd); old = json.load(open(f"{ROOT}/nav/stairs_model.json"))
L = lambda m: dict(mu=[float(v) for v in m[0]], sg=[float(v) for v in m[1]], w=[float(v) for v in m[2]])
new = dict(features=old["features"], stairs=L(ms), up_vs_down=L(md), trained_on=walks, n_stairs_train=[int(len(ya)), int(ya.sum())], n_dir_train=[int(len(yd)), int(yd.sum())], note=old["note"] + " Retrained on all 16 labelled walks (2026-12-19 and 2026-12-20).")
json.dump(new, open(f"{ROOT}/nav/stairs_model.json.new", "w")); print("train frames", new["n_stairs_train"], "dir frames", new["n_dir_train"])
