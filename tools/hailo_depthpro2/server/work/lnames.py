import re
from collections import Counter
from hailo_sdk_client import ClientRunner
r=ClientRunner(har="p9_q.har"); d=r.get_hn_dict() if hasattr(r,"get_hn_dict") else r.get_hn(); L=list(d["layers"]) if isinstance(d,dict) else re.findall(r'"(depthpro2s_256x192/[a-z_0-9]+)": *\{',d)
print(Counter(re.sub(r"\d+","#",n.split("/")[-1]) for n in L))
