"""Show WHICH pixels make the live 'ahead' cue (nearest solid cluster) on recorded frames, with simple appearance stats, to separate real obstacles
from stereo phantoms (window glare, textureless walls).  usage: cluster_view.py out.jpg walk:frame [walk:frame ...]"""
import sys, os, json, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth
from nav.hazards import Geometry, obstacle_ok, sectors, MIN_POINTS
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd); geo.set(1.3, 0.0)

def cluster(depth, zone="ahead"):
    """The cue the live code would emit (nearest SOLID cluster, same function as the pipeline) -> (mask, dist, zone) or None."""
    from nav.hazards import analyse_cues, SIDE_RANGE_M
    dbg = []; cues = analyse_cues(depth, geo, None, dbg)
    cand = [(c, k) for c, (n, k) in zip(cues, dbg) if c["dist"] < (1.0 if c["zone"] == "ahead" else SIDE_RANGE_M)]
    if not cand: return None
    c, k = min(cand, key=lambda t: t[0]["dist"]); return k, c["dist"], (c["zone"], c["az"])


def stats(L, k):
    g = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY); v = g[k]; ys, xs = np.nonzero(k)
    lap = cv2.Laplacian(g, cv2.CV_32F); return dict(row=int(np.median(ys)), col=int(np.median(xs)), bright=float(v.mean()), sat=float((v > 240).mean()),
                                                  tex=float(np.abs(lap[k]).mean()), n=int(k.sum()))

if __name__ == "__main__":
    tiles = []
    for a in sys.argv[2:]:
        w, i = a.split(":"); i = int(i); w = [x for x in os.listdir(W) if x.endswith(w) or x == w][0]
        L = cv2.imread(f"{W}{w}/left/{i:06d}.jpg"); R = cv2.imread(f"{W}{w}/right/{i:06d}.jpg"); sd.tf.reset(); depth, rect = sd.compute(L, R)
        c = cluster(depth)
        if c is None or len(tiles) >= 16: continue
        im = rect.copy(); txt = "no cue"
        if c:
            k, d, _ = c; _ = (_,); im[k] = (0.4 * im[k] + 0.6 * np.array([0, 0, 255])).astype(np.uint8); s = stats(rect, k)
            txt = f"{_[0][0]} d{d:.2f} az{_[0][1]:+.0f}"
        cv2.putText(im, f"{w[9:15]}#{i} {txt}", (4, 22), 0, 0.6, (0, 255, 255), 2); tiles.append(cv2.resize(im, (328, 246)))
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
