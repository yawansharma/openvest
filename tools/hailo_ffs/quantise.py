"""Parse -> int8 quantise (real-frame calibration) -> compile to HEF, for one Fast-FoundationStereo piece.  Run in the dfc venv inside ~/openvest_offline/hailo/ffs:
  quantise.py <name> <model.onnx> <input:NCHWshape;...> <calib.npz with one array per input, NHWC float> [--level=N] [--alls=file] [--nocompile] [--multi] [--ends=a,b]"""
import sys, os, numpy as np
from hailo_sdk_client import ClientRunner
name, onnx_, shp, cal = sys.argv[1:5]; opt = lambda k, d="": next((a.split("=", 1)[1] for a in sys.argv if a.startswith(k + "=")), d)
ins = {a.split(":")[0]: [int(x) for x in a.split(":")[1].split(",")] for a in shp.split(";")}
r = ClientRunner(hw_arch="hailo8"); ends = opt("--ends").split(",") if opt("--ends") else None
r.translate_onnx_model(onnx_, name, net_input_shapes=ins, end_node_names=ends); r.save_har(f"{name}.har"); print("PARSED", name, flush=True)
C = np.load(cal); layers = [l for l in r.get_hn_dict()["layers"].items() if l[1]["type"] == "input_layer"]
data = {}
for (ln, l), key in zip(layers, ins):                       # input layers come in the order of the model inputs
    data[ln] = C[key].astype(np.float32); print(ln, tuple(l["output_shapes"][0][1:]), "<-", key, data[ln].shape, flush=True)
alls = open(opt("--alls")).read() if opt("--alls") else ""
r.load_model_script(f"model_optimization_flavor(optimization_level={opt('--level', '1')}, compression_level=0)\n" + alls + "\n")
r.optimize(data); r.save_har(f"{name}_q.har"); print("QUANTISED", name, flush=True)
if "--nocompile" not in sys.argv:
    if "--multi" in sys.argv: r.load_model_script("context_switch_param(mode=enabled)\n")
    open(f"{name}.hef", "wb").write(r.compile()); print("COMPILED", name, flush=True)
    try:
        pr = r.profile(); pr = pr if isinstance(pr, dict) else __import__("json").loads(pr); sm = pr.get("summary", pr)
        print("PROFILE", name, {k: v for k, v in sm.items() if isinstance(v, (int, float, str)) and any(w in k for w in ("fps", "latency", "util", "context", "bandwidth", "power"))}, flush=True)
    except Exception as e: print("PROFILE failed", repr(e)[:200], flush=True)
