"""Does the Hailo compiler (DFC 3.34, Hailo-8) even accept this ONNX?  usage (in the dfc venv, in ~/openvest_offline/hailo/ffs): parse_probe.py <model.onnx> <input_name:shape e.g. image:1,3,448,672> [end_node ...]"""
import sys
from hailo_sdk_client import ClientRunner
p, shp = sys.argv[1], sys.argv[2]; nm, dims = shp.split(":"); dims = [int(x) for x in dims.split(",")]
r = ClientRunner(hw_arch="hailo8")
try:
    r.translate_onnx_model(p, "probe", net_input_shapes={nm: dims}, end_node_names=sys.argv[3:] or None)
    print("PARSE OK", p, "layers:", len(r.get_hn_dict()["layers"]))
except Exception as e:
    print("PARSE FAILED:", type(e).__name__, str(e)[:700])
