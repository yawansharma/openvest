import collections, re
from hailo_sdk_client import ClientRunner
L = ClientRunner(har="split.har").get_hn_dict()["layers"]
narrow = collections.defaultdict(list)
for k, v in L.items():
    sh = v.get("output_shapes") or v.get("output_shape")
    if sh and 5 in [d for s in (sh if isinstance(sh[0], list) else [sh]) for d in s[1:3]]:
        narrow[v["type"]].append(k.split("/")[-1])
for t, n in narrow.items(): print("NARROW", t, len(n), " ".join(n))
