"""How far apart in time are the left and right pictures of one stereo pair? (nav must be stopped)
Compares: (A) how the vest grabs pairs now (left, then right, one after the other), (B) both cameras running freely and pairing the frames whose sensor timestamps are closest.
usage: sync_check.py [n_pairs]"""
import sys, time, threading, collections, numpy as np
from picamera2 import Picamera2
from libcamera import Transform
LEFT, RIGHT, FLIP, N = 1, 0, 1, int(sys.argv[1]) if len(sys.argv) > 1 else 150
def open_cams(fps, size):
    cams = {}
    for name, idx in (("left", LEFT), ("right", RIGHT)):
        c = Picamera2(idx); c.configure(c.create_video_configuration(main={"size": size, "format": "RGB888"}, controls={"FrameRate": fps}, transform=Transform(hflip=FLIP, vflip=FLIP), buffer_count=4)); c.start(); cams[name] = c
    time.sleep(1.5); return cams
def stats(tag, d):
    d = np.abs(np.array(d)) / 1e6; print(f"{tag}: |left-right time gap| median {np.median(d):.1f} ms, 90% under {np.percentile(d,90):.1f} ms, worst {d.max():.1f} ms  ({len(d)} pairs)", flush=True)
def sequential(cams):          # exactly the vest's way: wait for a left frame, then wait for a right frame
    gaps = []
    for _ in range(N):
        a = cams["left"].capture_metadata(); b = cams["right"].capture_metadata(); gaps.append(b["SensorTimestamp"] - a["SensorTimestamp"])
    return gaps
def paired(cams, secs=N / 15.0):    # free-running: remember recent frame times of each camera, pair each left frame with the closest right frame
    ts = {"left": collections.deque(maxlen=200), "right": collections.deque(maxlen=200)}; stop = threading.Event()
    def run(k):
        while not stop.is_set(): ts[k].append(cams[k].capture_metadata()["SensorTimestamp"])
    th = [threading.Thread(target=run, args=(k,)) for k in ts]; [t.start() for t in th]; time.sleep(secs); stop.set(); [t.join() for t in th]
    R = np.array(ts["right"]); return [int(R[np.argmin(np.abs(R - t))] - t) for t in ts["left"]]
for fps, size in ((20, (656, 492)), (60, (640, 480))):
    cams = open_cams(fps, size); print(f"--- {fps} frames/s, {size[0]}x{size[1]}"); stats("A vest way (left then right)", sequential(cams)); stats("B closest-timestamp pairing", paired(cams))
    for c in cams.values(): c.stop(); c.close()
