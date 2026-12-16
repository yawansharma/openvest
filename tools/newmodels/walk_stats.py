"""Plain counts for the walk videos (no ground truth).  usage: walk_stats.py <walkvid_dir> <out.json> <walk_id>...
per walk and network: % of the picture rows with a distance (disparity 1..77 px); % nearer than 2 m; typical change of the distance from one video frame to the next
(median |log(depth_t / depth_t-1)| over pixels valid in both; the camera really moves, so this is not zero for a perfect map)."""
import sys, json, numpy as np
d, out, walks = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:]; FB = 537.0 * 0.06; res = {}
for w in walks:
    r = {}
    for m in ("raft", "ffs"):
        Z = np.load(f"{d}/{w}_{m}.npz"); D = Z["disp"][:, 59:].astype(np.float32); ok = (D > 1) & (D < 77); dep = np.where(ok, FB / np.maximum(D, 1e-3), np.nan)
        ch = [np.median(np.abs(np.log(dep[k][ok[k] & ok[k - 1]] / dep[k - 1][ok[k] & ok[k - 1]]))) for k in range(1, len(D)) if (ok[k] & ok[k - 1]).sum() > 1000]
        r[m] = dict(has_distance=float(100 * ok.mean()), near2m=float(100 * ((dep < 2) & ok).mean()), change=float(np.mean(ch)), ms=float(np.mean(Z["ms"][1:])), frames=int(len(D)))
    res[w] = r; print(w, {m: {k: round(v, 3) for k, v in r[m].items()} for m in r})
json.dump(res, open(out, "w"), indent=1)
