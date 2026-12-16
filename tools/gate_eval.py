"""Sound / no sound at hand-judged frames under the current env settings (NEURAL_GATE etc.).  want 1 = a real obstacle (should sound), 0 = false alarm (should be silent).
usage: gate_eval.py   (prints one line: right/total and the wrong frames)"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools.replay import load, rerun
import tools.ref_probe as RP
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
by = {}
for n, i, want in RP.CASES: by.setdefault(n, []).append((i, want))
good = tot = 0; bad = []
only = sys.argv[1:] 
for n, L in by.items():
    if only and n not in only: continue
    full = [x for x in os.listdir(W) if x.endswith(n)][0]; meta, recs, _ = load(W + full); out = {o["i"]: o for o in rerun(W + full, recs, meta)}
    for i, want in L:
        o = out[i]; snd = bool(o["audio"]) and not o.get("blurred"); tot += 1
        if snd == bool(want): good += 1
        else: bad.append(f"{n[:6]}#{i}({'missed' if want else 'false'})")
print(json.dumps({"good": good, "tot": tot, "bad": bad}))
