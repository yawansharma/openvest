"""One table for several depth methods / cue rules, scored ONLY against independent labels.  usage: matcher_report.py <method> <method> ...   (results of raft_compare.py in ev_raft/)
 1. 8 hand-labelled walks (real labels): false-alarm frames, missed frames (+-3 frames), beep distance vs the label's distance
 2. the 30 frames judged by eye (tools/ref_probe.CASES)
 3. the tree / foliage frames you called false alarms (135830_walk-9 #307 #312 #367 #371 #437): should be silent
 4. context only (NOT a score): how often each method beeps compared with the vest's stereo on all walks
Every table is computed on the walks / frames that ALL listed methods have, so the numbers are comparable."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..")); E = os.path.join(H, "..", "ev_raft") + "/"; W = os.path.join(H, "..", "captures", "walks") + "/"
import tools.ref_probe as RP
M = sys.argv[1:] or ["sgbm", "raft"]; walks = sorted(os.listdir(W))
ev = {m: {w: json.load(open(E + "%s_%s.json" % (m, w))) for w in walks if os.path.exists(E + "%s_%s.json" % (m, w))} for m in M}
common = [w for w in walks if all(w in ev[m] for m in M)]; print("methods:", ", ".join(M), "| walks that all of them have:", len(common), "of", len(walks))
FOL = [("135830_walk-9", i, 0) for i in (307, 312, 367, 371, 437)]
def full(name): return [x for x in walks if x.endswith(name)][0]
print("\n1. HAND-LABELLED WALKS (+-3 frames)   false alarm = beep with no obstacle label near; missed = obstacle label with no beep near")
lab = [w for w in common if w.startswith("20261212_")]; tot = {m: [0, 0, 0, 0] for m in M}; dist = {m: [] for m in M}
for w in lab:
    A = json.load(open(W + w + "/annotations.json")); ref = A.get("reference_m", {}); row = []
    for m in M:
        R = ev[m][w]; ids = [r[0] for r in R]; T = {}
        for sg in A["segments"]:
            for i in ids:
                if sg["f0"] <= i <= sg["f1"]: T[i] = sg["label"] == "obstacle_ahead"
        snd = {r[0]: r[1] for r in R}; tol = 3
        fa = sum(1 for k, i in enumerate(ids) if snd[i] and not any(T.get(j) for j in ids[max(0, k - tol):k + tol + 1]))
        ms = sum(1 for k, i in enumerate(ids) if T.get(i) and not any(snd[j] for j in ids[max(0, k - tol):k + tol + 1]))
        nT = sum(T.values()); nc = len(ids) - nT
        for x, v in enumerate((fa, nc, ms, nT)): tot[m][x] += v
        for r in R:
            if T.get(r[0]) and r[1] and r[2] is not None and ref.get(str(r[0])) is not None: dist[m].append(abs(r[2] - ref[str(r[0])]))
        row.append(f"{fa}/{nc} {ms}/{nT}")
    print("  %-20s %s" % (w[9:], "   ".join(f"{m}: {r}" for m, r in zip(M, row))))
print("  (each cell: false-alarm frames / clear frames, missed / obstacle frames)")
for m in M:
    t = tot[m]; d = dist[m]
    print(f"  TOTAL {m:12s}: false-alarm {t[0]}/{t[1]} ({100*t[0]/max(1,t[1]):.1f}%), missed {t[2]}/{t[3]} ({100*t[2]/max(1,t[3]):.1f}%)" + (f", beep distance vs label: median {100*np.median(d):.0f} cm, 90% within {100*np.percentile(d, 90):.0f} cm (n={len(d)}; label distances came from stereo, so they favour stereo)" if d else ""))
def judged(cases, title):
    print("\n" + title)
    ok_cases = [(n, i, w) for n, i, w in cases if all(full(n) in ev[m] and any(r[0] == i for r in ev[m][full(n)]) for m in M)]
    for m in M:
        good = 0; bad = []
        for n, i, want in ok_cases:
            r = [x for x in ev[m][full(n)] if x[0] == i][0]; ok = bool(r[1]) == bool(want); good += ok
            if not ok: bad.append(f"{n[:6]}#{i}({'missed' if want else 'false'}{'' if r[2] is None else ' %.2f m' % r[2]})")
        print(f"  {m:12s}: {good}/{len(ok_cases)} right; wrong: {', '.join(bad) or '-'}")
judged(RP.CASES, "2. THE 30 FRAMES YOU JUDGED BY EYE (1 = real obstacle should beep, 0 = should be silent)")
judged(FOL, "3. TREE / FOLIAGE FRAMES (all should be silent)")
print("\n4. CONTEXT ONLY (not a score): frames where each method beeps, on the walks all have; 'vs sgbm' = also / only")
if "sgbm" in M:
    base = {w: {r[0]: r[1] for r in ev["sgbm"][w]} for w in common}
    for m in M:
        a = b = both = n = 0
        for w in common:
            Rr = {r[0]: r[1] for r in ev[m][w]}
            for i, s in base[w].items():
                if i in Rr: n += 1; a += s; b += Rr[i]; both += s and Rr[i]
        print(f"  {m:12s}: beeps on {b} of {n} frames; with sgbm {both}, only {m} {b-both}, only sgbm {a-both}")
