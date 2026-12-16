"""Does a source of depth give a STEADY decision over neighbouring frames, the way the vest decides (a cue sounds only after it was seen in >=3 frames, >=2 if closer than 1 m)?
Feeds 5 consecutive recorded frames per case through the vest's own decision code (cues -> unlevelled filter -> Gate/Steer -> Arbiter) for:
  vest raw stereo | shift fix + smoothing | RAFT on the Hailo-8 (disparity from pi_raft.py).     usage: window_check.py <pi_disparity.npz> <walk_dir> <last frame ids...>"""
import os, sys, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from nav.depth import StereoDepth; from nav.depthfix import FixedStereoDepth
from nav.hazards import Geometry, analyse_cues, unlevelled_filter
from nav.arbiter import Arbiter, Gate, Steer
from nav.quality import BlurGate
D = np.load(sys.argv[1]); wd = sys.argv[2].rstrip("/"); last = [int(x) for x in sys.argv[3:]]; N = 5
hl = {int(i): d for i, d in zip(D["ids"], D["disp"])}
live = {}
for line in open(wd + "/decisions.jsonl"):
    try: j = json.loads(line)
    except Exception: continue
    if "i" in j: live[int(j["i"])] = j
def img(k, i): return cv2.imread(f"{wd}/{k}/{i:06d}.jpg")
def run(name, depth_of, ids, sd):
    geo, arb, gate, steer, blur = Geometry(sd), Arbiter(lambda *a, **k: None), Gate(), Steer(), BlurGate(); rows = []
    for n, i in enumerate(ids):
        depth = depth_of(i); proj = geo.project(depth); bl, _ = blur.update(img("left", i)); raw = []
        if not bl:
            raw = analyse_cues(depth, geo, proj); raw, plane, _ = unlevelled_filter(raw, depth, geo, proj)
        audio, _, _ = arb.update(gate.filter(raw) + steer.decide(raw), 100.0 + 0.1 * n, 0)
        cues = ",".join(f"{c['kind']}@{c['dist']:.1f}m/{c['az']:+.0f}" for c in raw if c["kind"] in ("obstacle", "overhead", "drop")) or "-"
        snd = ",".join(f"{a['kind']}@{a['dist']:.1f}m" for a in audio) or "silent"
        rows.append((i, "BLURRED-held" if bl else cues, snd))
    return rows
out = []
for L in last:
    ids = list(range(L - N + 1, L + 1)); res = {}
    plain = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); sd0 = plain
    res["vest raw stereo"] = run("raw", lambda i: plain.compute(img("left", i), img("right", i))[0], ids, plain)
    fx = FixedStereoDepth(size=(656, 492), rows=(0.12, 1.0), fix=True, smooth=True)
    res["shift fix + smoothing"] = run("fx", lambda i: fx.compute(img("left", i), img("right", i))[0], ids, fx)
    def hailo(i):
        h = sd0.y1 - sd0.y0; PT = (448 - h) // 2; d = hl[i][PT:PT + h, 8:664]; ok = (d > 1) & (d < 77); dep = np.full((492, 656), np.nan, np.float32)
        dep[sd0.y0:sd0.y1] = np.where(ok, sd0.f * sd0.B / np.maximum(d, 1e-3), np.nan); return dep
    res["RAFT on Hailo-8"] = run("hl", hailo, ids, sd0)
    out.append((L, res))
    print(f"\n=== window ending at frame {L}  (frames {ids[0]}..{L}); what the vest did live at {L}: {live.get(L, {}).get('audio')} ===")
    for k, rows in res.items():
        print(f"  {k}:")
        for i, c, s in rows: print(f"     frame {i}: cues {c:46s} -> {s}")
json.dump([(L, {k: [list(r) for r in v] for k, v in res.items()}) for L, res in out], open(os.path.dirname(os.path.abspath(sys.argv[1])) + "/window_check.json", "w"))
