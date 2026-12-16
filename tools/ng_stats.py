"""Overlap of every stereo obstacle cue with the neural net's nearest 25%, vs. the truth.
usage: ng_stats.py   (reads NGSTAT lines from ng_out/*.txt on stdin-free: run replay with NG_STAT=1 NEURAL_GATE=1 NEURAL_FRAC=0 first)"""
import os, sys, re, json, glob, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tools.ref_probe as RP
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
truth = {}                                                    # (walk, frame) -> 1 real / 0 false alarm, from the hand-judged frames and the hand-labelled walks
for n, i, want in RP.CASES:
    for w in os.listdir(W):
        if w.endswith(n): truth[(w, i)] = want
for w in os.listdir(W):
    f = W + w + "/annotations.json"
    if w.startswith("20261212") and os.path.exists(f):
        for sg in json.load(open(f))["segments"]:
            for i in range(sg["f0"], sg["f1"] + 1): truth[(w, i)] = 1 if sg["label"].startswith("obstacle") else 0
rows = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/*.txt"):
    for ln in open(f):
        m = re.match(r"NGSTAT \('([^']+)', (\d+)\) (\S+) cue_px=(\d+) overlap_px=(\d+) frac_cue=([\d.]+) frac_quartile=([\d.]+) dist=([\d.]+)", ln)
        if m and (m[1], int(m[2])) in truth: rows[(m[1], int(m[2]))].append(dict(ov=int(m[5]), fc=float(m[6]), fq=float(m[7]), cue=int(m[4]), d=float(m[8])))
json.dump([[k[0], k[1], truth[k], v] for k, v in rows.items()], open(sys.argv[2], "w"))
print(len(rows), "frames with a stereo cue;", sum(1 for k in rows if truth[k]), "real,", sum(1 for k in rows if not truth[k]), "false")
