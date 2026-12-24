from hailo_sdk_client import ClientRunner
L = ClientRunner(har="depthpro2s_256x192.har").get_hn_dict()["layers"]
last_mm = None; out = []
for k, v in L.items():
    n = k.split("/")[-1]
    if v["type"] in ("conv", "matmul", "softmax", "deconv", "dw", "space_to_depth", "concat", "slice", "normalization"): out.append(n)
print("SEQ", " ".join(out))
