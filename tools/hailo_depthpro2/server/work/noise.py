"""Which layer loses the most accuracy when rounded: Hailo layer noise analysis of one quantised setting.  usage: noise.py <name>"""
import sys, numpy as np
from hailo_sdk_client import ClientRunner
name = sys.argv[1]
r = ClientRunner(har=name + "_q.har")
imgs = np.load("calib_256x192.npz")["images"].astype(np.float32)[5::32][:4]
r.analyze_noise(imgs, batch_size=1, data_count=len(imgs)); r.save_har(name + "_noise.har"); print("ANALYSED", flush=True)
st = r.get_params_statistics()
keys = [k for k in st.keys() if "layer_noise_analysis" in k]
print("KINDS", sorted(set(k.split("layer_noise_analysis/")[1] for k in keys))[:12])
rows = []
for k in keys:
    if k.endswith("layer_noise_analysis/snr"):
        v = st[k]; v = np.ravel(getattr(v, "value", v)).astype(float)
        rows.append((float(v.min()), k.split("/layer_noise_analysis")[0].split("/", 1)[-1]))
for v, k in sorted(rows)[:15]: print("WORST %7.1f dB  %s" % (v, k))
print("COUNT", len(rows))
