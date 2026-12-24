from hailo_sdk_client import ClientRunner
import collections, re
r = ClientRunner(hw_arch="hailo8"); r.translate_onnx_model("depthpro2s_256x192.onnx", "depthpro2s_256x192"); r.save_har("depthpro2s_256x192.har")
print("LAYERS", dict(collections.Counter(re.sub(r"[0-9]+$", "", k.split("/")[-1]) for k in r.get_hn_dict()["layers"])))
