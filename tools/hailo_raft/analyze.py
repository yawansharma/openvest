"""Per-layer noise (SNR) of a quantised piece, to find the layers that lose the most precision.   usage: analyze.py step [n]   (run in hailo/ with the DFC venv)"""
import sys, numpy as np
from hailo_sdk_client import ClientRunner
m = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
r = ClientRunner(har=f"raft_{m}_q.har"); C = np.load("calib.npz"); sel = np.arange(0, len(C["net0"]), max(1, len(C["net0"]) // n))[:n]
ins = [l for l in r.get_hn_dict()["layers"].items() if l[1]["type"] == "input_layer"]; data = {}
for name, l in ins:
    shp = tuple(l["output_shapes"][0][1:]); hit = [k for k in ("net0", "net1", "zqr0", "zqr1", "corr", "flow") if tuple(C[k].shape[1:]) == shp]; assert len(hit) == 1, (name, shp); data[name] = C[hit[0]][sel].astype(np.float32); print(name, shp, hit[0])
res = r.analyze_noise(data, batch_size=1, data_count=len(sel)); print("ANALYZED", type(res))
import pickle; pickle.dump(res, open(f"an_{m}.pkl", "wb"))
try:
    items = sorted(res.items(), key=lambda kv: float(np.min(kv[1])) if not isinstance(kv[1], dict) else 0)
    for k, v in items[:25]: print("LAYER", k, v)
except Exception as e: print("print failed", e, str(res)[:1500])
