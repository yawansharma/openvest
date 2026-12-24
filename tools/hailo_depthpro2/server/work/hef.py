"""Compile a quantised HAR into a chip file.  usage: hef.py <name>"""
import sys, time
from hailo_sdk_client import ClientRunner
n = sys.argv[1]; t = time.time()
r = ClientRunner(har=n + "_q.har"); print("LOADED", flush=True)
b = r.compile(); open(n + ".hef", "wb").write(b); r.save_har(n + "_c.har")
print("COMPILED %s %.1f MB in %.0f min" % (n, len(b) / 1e6, (time.time() - t) / 60), flush=True)
