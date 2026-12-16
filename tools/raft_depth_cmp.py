"""How far RAFT-Stereo depth and the vest's stereo depth disagree, per walk (counts, so walks can be added up).   usage: raft_depth_cmp.py <walk folder name>
Only the 0.3-2.0 m range that drives the beeps; RAFT is treated as the reference (it is the stronger matcher, NOT ground truth)."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
import tools.build_review as B
w = sys.argv[1]; W = os.path.join(H, "..", "captures", "walks") + "/"
S = np.load(W + w + "/depth_cache_%s.npz" % B.tag_for(w))["depth"]; R = np.load(W + w + "/depth_cache_raft.npz")["depth"]; assert S.shape == R.shape
BINS = np.linspace(0, 1, 201); res = dict(walk=w, frames=len(S))
for name, lo, hi in (("0.3-0.7", 0.3, 0.7), ("0.7-1.0", 0.7, 1.0), ("1.0-2.0", 1.0, 2.0)):
    hist = np.zeros(len(BINS) + 1, np.int64); n = nbad10 = nbad20 = nm2 = nholes = ntot = 0
    for k in range(len(S)):
        s = S[k].astype(np.float32); r = R[k].astype(np.float32)
        with np.errstate(invalid="ignore"): sel = np.isfinite(r) & (r >= lo) & (r < hi)
        ntot += int(sel.sum()); both = sel & np.isfinite(s); nholes += int((sel & ~np.isfinite(s)).sum())
        e = np.abs(s[both] - r[both]); rel = e / r[both]; n += rel.size; nbad10 += int((rel > 0.10).sum()); nbad20 += int((rel > 0.20).sum()); nm2 += int((e > 0.2).sum())
        hist += np.bincount(np.searchsorted(BINS, rel), minlength=len(BINS) + 1)
    res[name] = dict(ref_valid=ntot, both=n, stereo_hole=nholes, rel10=nbad10, rel20=nbad20, abs20cm=nm2, hist=hist.tolist())
sn = sr = sf = 0
for k in range(len(S)):                                             # stereo says "close" (0.3-1.0 m); what does RAFT say there?
    s = S[k].astype(np.float32); r = R[k].astype(np.float32)
    with np.errstate(invalid="ignore"): near = np.isfinite(s) & (s >= 0.3) & (s < 1.0)
    sn += int(near.sum()); sr += int((near & np.isfinite(r) & (r >= 1.5)).sum()); sf += int((near & ~np.isfinite(r)).sum())
res["stereo_near"] = dict(n=sn, raft_far=sr, raft_none=sf); os.makedirs(os.path.join(H, "..", "ev_raft"), exist_ok=True)
json.dump(res, open(os.path.join(H, "..", "ev_raft", "depth_%s.json" % w), "w")); print("ok", w)
