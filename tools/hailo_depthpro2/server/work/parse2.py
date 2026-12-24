import sys
from hailo_sdk_client import ClientRunner
r = ClientRunner(hw_arch="hailo8"); r.translate_onnx_model(sys.argv[1], "depthpro2s_256x192"); r.save_har(sys.argv[2]); print("PARSED", sys.argv[2])
