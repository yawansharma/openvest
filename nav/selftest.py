#!/usr/bin/env python3
"""Self-test (guide 15.3). Run with the nav service stopped:  sudo systemctl stop nav; python3 -m nav.selftest"""
import os, sys, time, subprocess
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
R = []
def rec(name, status, detail=""): R.append((name, status, detail)); print(f"[{status:4s}] {name}: {detail}", flush=True)

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()

if sh("systemctl is-active nav") == "active":
    print("nav service is running and owns the cameras/NPU: run `sudo systemctl stop nav` first"); sys.exit(2)

try:
    import cv2
    rec("python deps", "PASS", f"numpy {np.__version__}, OpenCV {cv2.__version__}")
except Exception as e: rec("python deps", "FAIL", str(e))

t = float(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000; thr = sh("vcgencmd get_throttled")
rec("cpu temp / throttling", "PASS" if t < 80 and thr.endswith("0x0") else "FAIL", f"{t:.1f} C, {thr}")

cams = None
try:
    from picamera2 import Picamera2
    n = len(Picamera2.global_camera_info()); rec("cameras (picamera2)", "PASS" if n >= 2 else "FAIL", f"{n} listed")
except Exception as e: rec("cameras (picamera2)", "FAIL", str(e))

try:
    from nav.app import open_cams, SIZE
    from nav.depth import StereoDepth
    cams = open_cams(); time.sleep(1)
    l, r = cams["left"].capture_array("lores"), cams["right"].capture_array("lores")
    sd = StereoDepth(size=SIZE, rows=(0.12, 1.0)); sd.compute(l, r)
    t0 = time.time(); d, _ = sd.compute(l, r); ms = (time.time() - t0) * 1000
    valid = float(np.isfinite(d[sd.y0:sd.y1]).mean())
    ok = l.shape == r.shape and ms < 250 and valid > 0.10
    rec("stereo capture + depth", "PASS" if ok else "FAIL", f"frames {l.shape}, SGBM {ms:.0f} ms, valid {valid*100:.0f}%, brightness L/R {l.mean():.0f}/{r.mean():.0f}")
except Exception as e: rec("stereo capture + depth", "FAIL", repr(e))
finally:
    if cams: [c.stop() for c in cams.values()]

try:
    from nav.detector import Detector
    d = Detector(); img = np.zeros((492, 656, 3), np.uint8); d.detect(img)
    t0 = time.time(); [d.detect(img) for _ in range(20)]; ms = (time.time() - t0) / 20 * 1000
    rec("Hailo accelerator", "PASS", f"{sh('hailortcli fw-control identify | grep -E \"Device Arch|Firmware\" | tr -s \" \" | tr \"\\n\" \";\"')} inference {ms:.0f} ms; output = per-class [N,5] boxes (verified in detector.py)")
    d.close()
except Exception as e: rec("Hailo accelerator", "FAIL", repr(e))

try:
    from nav.sound import spatial_wav
    env = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    print("   (listen: LEFT beep, then RIGHT beep, then speech)", flush=True)
    for az in (-80, 80):
        p = subprocess.run(["pw-play", "-"], input=spatial_wav(800, 0.25, az), env=env, capture_output=True); time.sleep(0.2)
    rec("audio output", "PASS" if p.returncode == 0 else "FAIL", "left beep then right beep played (confirm by ear: correct sides?)")
    q = subprocess.run('espeak-ng -v en-us --stdout "Self test. Speech works." | pw-play -', shell=True, env=env, capture_output=True)
    rec("TTS", "PASS" if q.returncode == 0 else "FAIL", "espeak-ng spoke (confirm by ear)")
except Exception as e: rec("audio/TTS", "FAIL", repr(e))

rec("GNSS", "SKIP", "no GNSS receiver installed"); rec("IMU", "SKIP", "no IMU installed")
bad = [r for r in R if r[1] == "FAIL"]; print(f"\n{len(R)-len(bad)} ok/skip, {len(bad)} FAIL"); sys.exit(1 if bad else 0)
