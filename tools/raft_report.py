"""Adds up the results of raft_compare.py / raft_depth_cmp.py -> one comparison, stereo (SGBM, what the vest runs) vs RAFT-Stereo realtime.  usage: raft_report.py"""
import os, sys, json, glob, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..")); E = os.path.join(H, "..", "ev_raft") + "/"; W = os.path.join(H, "..", "captures", "walks") + "/"
import tools.ref_probe as RP
walks = sorted(os.listdir(W)); ev = {m: {w: json.load(open(E + "%s_%s.json" % (m, w))) for w in walks if os.path.exists(E + "%s_%s.json" % (m, w))} for m in ("sgbm", "raft")}
done = [w for w in walks if w in ev["sgbm"] and w in ev["raft"]]; print("walks compared:", len(done), "of", len(walks))
# 1. depth disagreement
print("\n1. DEPTH: stereo vs RAFT (RAFT taken as reference), pixels 0.3-2.0 m, all walks")
D = [json.load(open(f)) for f in glob.glob(E + "depth_*.json")]
for b in ("0.3-0.7", "0.7-1.0", "1.0-2.0"):
    t = {k: sum(d[b][k] for d in D) for k in ("ref_valid", "both", "stereo_hole", "rel10", "rel20", "abs20cm")}; h = np.sum([d[b]["hist"] for d in D], 0); c = np.cumsum(h) / max(1, h.sum()); bins = np.linspace(0, 1, 201)
    med = bins[min(np.searchsorted(c, 0.5), 200)]; p90 = bins[min(np.searchsorted(c, 0.9), 200)]
    print(f"  RAFT depth {b} m: {t['ref_valid']/1e6:.1f} M px | stereo has no value for {100*t['stereo_hole']/max(1,t['ref_valid']):.1f}% | where both have a value: median error {100*med:.1f}%, 90% of pixels within {100*p90:.0f}%, off by >10%: {100*t['rel10']/max(1,t['both']):.1f}%, >20%: {100*t['rel20']/max(1,t['both']):.1f}%, off by >20 cm: {100*t['abs20cm']/max(1,t['both']):.1f}%")
sn = sum(d["stereo_near"]["n"] for d in D); print(f"  where stereo says 0.3-1.0 m ({sn/1e6:.1f} M px): RAFT says >=1.5 m for {100*sum(d['stereo_near']['raft_far'] for d in D)/max(1,sn):.1f}%, RAFT has no value for {100*sum(d['stereo_near']['raft_none'] for d in D)/max(1,sn):.1f}%")
# 2. hand-labelled walks
print("\n2. BEEPS vs HAND LABELS (8 hand-labelled walks; a frame is right if a beep/silence matches the label within +-3 frames)")
tot = {m: [0, 0, 0, 0] for m in ev}; dist = {m: [] for m in ev}
for w in [x for x in done if x.startswith("20261212_")]:
    A = json.load(open(W + w + "/annotations.json")); ref = A.get("reference_m", {}); row = []
    for m in ("sgbm", "raft"):
        R = ev[m][w]; ids = [r[0] for r in R]; T = {}
        for sg in A["segments"]:
            for i in ids:
                if sg["f0"] <= i <= sg["f1"]: T[i] = sg["label"] == "obstacle_ahead"
        snd = {r[0]: r[1] for r in R}; tol = 3
        fa = sum(1 for k, i in enumerate(ids) if snd[i] and not any(T.get(j) for j in ids[max(0, k - tol):k + tol + 1]))
        ms = sum(1 for k, i in enumerate(ids) if T.get(i) and not any(snd[j] for j in ids[max(0, k - tol):k + tol + 1]))
        nT = sum(T.values()); nc = len(ids) - nT
        for x, v in zip(range(4), (fa, nc, ms, nT)): tot[m][x] += v
        for r in R:
            if T.get(r[0]) and r[1] and r[2] is not None and ref.get(str(r[0])) is not None: dist[m].append(abs(r[2] - ref[str(r[0])]))
        row.append(f"{m}: false-alarm {fa}/{nc}, missed {ms}/{nT}")
    print("  %-22s %s" % (w[9:], " | ".join(row)))
for m in ("sgbm", "raft"): print(f"  TOTAL {m}: false-alarm frames {tot[m][0]}/{tot[m][1]} ({100*tot[m][0]/max(1,tot[m][1]):.1f}%), missed obstacle frames {tot[m][2]}/{tot[m][3]} ({100*tot[m][2]/max(1,tot[m][3]):.1f}%)")
for m in ("sgbm", "raft"):
    if dist[m]: print(f"  beep distance vs the label's distance ({m}, {len(dist[m])} frames): median error {100*np.median(dist[m]):.0f} cm, 90% within {100*np.percentile(dist[m], 90):.0f} cm   (label distances came from the stereo depth, so this favours stereo)")
# 3. judged frames
print("\n3. BEEPS vs the 30 frames you judged by eye (want 1 = real obstacle should beep, 0 = should be silent)")
for m in ("sgbm", "raft"):
    good = 0; bad = []; n = 0
    for name, i, want in RP.CASES:
        full = [x for x in walks if x.endswith(name)][0]
        if full not in ev[m]: continue
        row = [r for r in ev[m][full] if r[0] == i]
        if not row: continue
        n += 1; ok = bool(row[0][1]) == bool(want); good += ok
        if not ok: bad.append(f"{name[:6]}#{i}({'missed' if want else 'false'})")
    print(f"  {m}: {good}/{n} right; wrong: {', '.join(bad)}")
# 4. all walks
print("\n4. ALL WALKS: how often the two beep")
a = b = both = n = 0
for w in done:
    S = {r[0]: r[1] for r in ev["sgbm"][w]}; Rr = {r[0]: r[1] for r in ev["raft"][w]}
    for i in S:
        if i in Rr: n += 1; a += S[i]; b += Rr[i]; both += S[i] and Rr[i]
print(f"  {n} frames: stereo beeps on {a}, RAFT beeps on {b}, both {both}, only stereo {a-both}, only RAFT {b-both}")
