"""Compiler's own estimate for a quantised HAR: profile_har.py <name_q.har>.  Prints fps, latency and per-layer utilisation summary.  dfc venv."""
import sys, json
from hailo_sdk_client import ClientRunner
r = ClientRunner(hw_arch="hailo8", har=sys.argv[1])
r.load_model_script("")
res = r.profile()
d = res if isinstance(res, dict) else json.loads(res) if isinstance(res, str) else {}
s = d.get("summary", d)
print({k: s[k] for k in s if any(w in k for w in ("fps", "latency", "throughput", "bandwidth", "util", "contexts", "memory", "power"))} or list(d)[:20])
