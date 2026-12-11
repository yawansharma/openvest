#!/usr/bin/env python3
"""Sample the Pi 5 PMIC rails (vcgencmd pmic_read_adc). Usage: pmic_sample.py SECONDS [label]
Prints one summary line: mean/max total PMIC output power (sum of V*I over all rails), EXT5V_V, CPU temp, CPU load."""
import re, subprocess, sys, time, statistics as st

def read():
    out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True).stdout
    amps, volts = {}, {}
    for name, kind, val in re.findall(r"(\w+)_([AV]) (?:current|volt)\(\d+\)=([\d.]+)", out):
        (amps if kind == "A" else volts)[name] = float(val)
    rails = {n: volts[n] * amps[n] for n in amps if n in volts and n != "HDMI"}
    return sum(rails.values()), volts.get("EXT5V"), rails

def cpu_times():
    f = open("/proc/stat").readline().split()[1:]; v = list(map(int, f)); return v[3] + v[4], sum(v)

secs = float(sys.argv[1]); label = sys.argv[2] if len(sys.argv) > 2 else ""
P, V, R, T = [], [], [], []
i0, t0 = cpu_times(); end = time.time() + secs
while time.time() < end:
    p, v, r = read(); P.append(p); V.append(v); R.append(r)
    T.append(float(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000); time.sleep(0.4)
i1, t1 = cpu_times(); load = 100 * (1 - (i1 - i0) / (t1 - t0))
top = sorted(((sum(r[k] for r in R) / len(R), k) for k in R[0]), reverse=True)[:4]
print(f"{label:14s} n={len(P):3d}  P_mean={st.mean(P):5.2f} W  P_max={max(P):5.2f} W  5V_in={st.mean(V):.2f} V  "
      f"CPU={load:3.0f}%  temp={st.mean(T):4.1f}C  top rails: " + ", ".join(f"{k} {w:.2f}W" for w, k in top), flush=True)
