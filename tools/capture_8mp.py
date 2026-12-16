"""Take full-sensor (8 MP, 3280x2464) stereo pairs from the two vest cameras, same flip / left-right assignment as the nav service.
usage: capture_8mp.py <n_pairs> [seconds_between]      The nav service must be stopped (it holds the cameras).  Output: captures/8mp/<time>/left|right/NNNNNN.jpg
The cameras are read one after the other (not triggered together), so keep the scene still."""
import os, sys, time, cv2
from picamera2 import Picamera2
from libcamera import Transform
n = int(sys.argv[1]); gap = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
LEFT, RIGHT = int(os.environ.get("CAM_LEFT", 1)), int(os.environ.get("CAM_RIGHT", 0)); FLIP = os.environ.get("CAM_FLIP", "1") == "1"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "8mp", time.strftime("%Y%m%d_%H%M%S"))
for s in ("left", "right"): os.makedirs(f"{out}/{s}", exist_ok=True)
cams = {}
for name, idx in (("left", LEFT), ("right", RIGHT)):
    c = Picamera2(idx); c.configure(c.create_still_configuration(main={"size": (3280, 2464), "format": "RGB888"}, transform=Transform(hflip=FLIP, vflip=FLIP), buffer_count=2)); c.start(); cams[name] = c
time.sleep(2.5)       # exposure / gain settle
try:
    for k in range(n):
        t0 = time.time(); a = cams["left"].capture_array("main"); t1 = time.time(); b = cams["right"].capture_array("main"); t2 = time.time()
        for s, im in (("left", a), ("right", b)): cv2.imwrite(f"{out}/{s}/{k + 1:06d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"pair {k + 1}: {a.shape[1]}x{a.shape[0]}, left->right {1000 * (t2 - t1):.0f} ms apart", flush=True); time.sleep(gap)
finally:
    for c in cams.values(): c.stop(); c.close()
print("saved", os.path.realpath(out))
