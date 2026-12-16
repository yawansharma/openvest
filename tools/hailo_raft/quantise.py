"""Hailo compiler step 2: quantise (int8) with calibration frames, then compile to a .hef.   usage: quantise.py <encl|encr|step> [opt_level] [--nocompile]
Needs hailo/raft_<m>.har from parse.py and hailo/calib.npz from make_calib.py.  Output: hailo/raft_<m>_q.har (--tag=, --alls=<model script file>, --reuse: skip quantising if it exists; --multi: allow several contexts), hailo/<model>.hef"""
import sys, os, numpy as np
from hailo_sdk_client import ClientRunner
m = sys.argv[1]; lvl = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1; compile_ = "--nocompile" not in sys.argv
opt = lambda k: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(k + "=")), "")
tag = opt("--tag"); extra = open(opt("--alls")).read() if opt("--alls") else ""      # --alls=file: extra model-script lines (e.g. 16-bit layers); --tag=x: keep results apart (raft_<m>x_q.har, raft_<m>x.hef)
r = ClientRunner(har=f"raft_{m}.har"); C = np.load("calib.npz")
ins = [l for l in r.get_hn_dict()["layers"].items() if l[1]["type"] == "input_layer"]
src = {"encl": {"left": C["left"]}, "encr": {"right": C["right"]}, "step": {k: C[k] for k in ("net0", "net1", "zqr0", "zqr1", "corr", "flow")}, "stepnm": {k: C[k] for k in ("net0", "net1", "zqr0", "zqr1", "corr", "flow")}}[m]
data = {}
for name, l in ins:
    shp = tuple(l["output_shapes"][0][1:]); hit = [k for k, v in src.items() if tuple(v.shape[1:]) == shp]
    if len(hit) != 1: sys.exit(f"cannot match input {name} {shp} to {list(src)}")
    data[name] = src[hit[0]].astype(np.float32); print(name, shp, "<-", hit[0])
r.load_model_script(f"model_optimization_flavor(optimization_level={lvl}, compression_level=0)\n" + extra + "\n")
if os.path.exists(f"raft_{m}{tag}_q.har") and "--reuse" in sys.argv: r = ClientRunner(har=f"raft_{m}{tag}_q.har")
else: r.optimize(data); r.save_har(f"raft_{m}{tag}_q.har"); print("QUANTISED", m)
if compile_:
    if "--multi" in sys.argv: r.load_model_script(opt("--cs") or "context_switch_param(mode=enabled)\n")      # let the compiler cut the network into several stages that run one after another
    hef = r.compile(); open(f"raft_{m}{tag}.hef", "wb").write(hef); print("COMPILED", m)
