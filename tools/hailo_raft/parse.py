"""Hailo compiler step 1: parse the ONNX files and list what the compiler cannot take.  usage: parse.py <onnx> <har_out>"""
import sys, os
from hailo_sdk_client import ClientRunner
onnx, har = sys.argv[1], sys.argv[2]; name = os.path.basename(onnx)[:-5]
r = ClientRunner(hw_arch="hailo8")
try:
    r.translate_onnx_model(onnx, name); r.save_har(har); print("PARSED OK", name)
except Exception as e:
    print("PARSE FAILED", name); print(str(e)[:3000])
