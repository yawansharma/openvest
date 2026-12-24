"""Compile a quantised HAR with extra compiler settings.  usage: hef2.py <har name> <output name> <extra script lines file>"""
import sys, time
from hailo_sdk_client import ClientRunner
n, o, x = sys.argv[1:4]; t = time.time()
r = ClientRunner(har=n + "_q.har"); print("LOADED", r.state, flush=True)
old = r.model_script or ""; r.load_model_script(old + "\n" + open(x).read()); print("SCRIPT", r.state, repr(r.model_script[-400:]), flush=True)
b = r.compile(); open(o + ".hef", "wb").write(b)
print("COMPILED %s %.1f MB in %.0f min" % (o, len(b) / 1e6, (time.time() - t) / 60), flush=True)
