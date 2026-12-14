"""Per-stage timing of the real pipeline on recorded frames (nav service should be stopped for clean numbers).
Usage: python3 -I tools/profile_pipeline.py captures/walks/<walk> [n_frames]"""
import sys, os, time, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_zones, analyse_cues, floor_cues, obstacle_ok, sectors
from nav.floor import analyse_floor
from nav.arbiter import Arbiter, Steer, Gate
import collections
d = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
fs = sorted(os.listdir(d + "/left"))[:N]
pairs = [(cv2.imread(f"{d}/left/{f}"), cv2.imread(f"{d}/right/{f}")) for f in fs]
sd = StereoDepth(rows=(0.12, 1.0)); geo = Geometry(sd); geo.set(1.2, 20.0)
arb, steer, gate = Arbiter(lambda *a, **k: None), Steer(), Gate()
T = collections.defaultdict(list)
def tm(k, t): T[k].append((time.perf_counter() - t) * 1000)
for n, (L, R) in enumerate(pairs):
    t = time.perf_counter(); l, r = sd.rectify(L, R); tm("rectify (2x colour remap)", t)
    t = time.perf_counter()
    gl = cv2.cvtColor(l[sd.y0:sd.y1], cv2.COLOR_BGR2GRAY); gr = cv2.cvtColor(r[sd.y0:sd.y1], cv2.COLOR_BGR2GRAY); tm("gray conversion", t)
    t = time.perf_counter()
    if sd.scale < 0.999:
        disp = sd.match_small(gl, gr); tm("SGBM (reduced res)", t)
        t = time.perf_counter(); disp = sd.tf.update(disp); tm("temporal filter (small grid)", t)
        t = time.perf_counter(); disp = sd.upsample(disp, gl.shape); tm("upsample to full size", t)
    else:
        H, ov = gl.shape[0], sd.overlap; mid = H // 2
        top = sd.pool.submit(sd.sgbm[0].compute, gl[:mid + ov], gr[:mid + ov]); bot = sd.sgbm[1].compute(gl[mid - ov:], gr[mid - ov:])
        dd = np.vstack([top.result()[:mid], bot[ov:]]); tm("SGBM (2 strips parallel)", t)
        t = time.perf_counter(); disp = dd.astype(np.float32) / 16.0; disp[disp <= 1.0] = np.nan; disp[disp >= sd.max_disp - 3.0] = np.nan; tm("disparity to float + invalid", t)
    if sd.scale >= 0.999:
        t = time.perf_counter(); disp = sd.tf.update(disp); tm("temporal filter", t)
    t = time.perf_counter(); depth = np.full(sd.size[::-1], np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): depth[sd.y0:sd.y1] = sd.f * sd.B / disp
    tm("depth = fB/d", t)
    t = time.perf_counter(); proj = geo.project(depth); tm("geometry projection (F,X,height)", t)
    t = time.perf_counter(); ok = obstacle_ok(*proj); tm("obstacle_ok (opening + blobs)", t)
    t = time.perf_counter(); z = analyse_zones(depth, geo, proj); tm("analyse_zones", t)
    t = time.perf_counter(); fl = analyse_floor(depth, geo, proj=proj); tm("analyse_floor", t)
    t = time.perf_counter(); raw = analyse_cues(depth, geo, proj) + floor_cues(fl); tm("analyse_cues (+solid test)", t)
    t = time.perf_counter(); arb.update(gate.filter(raw) + steer.decide(raw), time.time(), 0); tm("arbiter/gate/steer", t)
print("%-36s %8s %8s" % ("stage", "median ms", "p90 ms"))
tot = 0
for k, v in T.items():
    m = float(np.median(v[3:])); tot += m; print("%-36s %8.1f %8.1f" % (k, m, float(np.percentile(v[3:], 90))))
print("%-36s %8.1f   -> %.1f fps single-threaded" % ("TOTAL (sequential)", tot, 1000 / tot))
