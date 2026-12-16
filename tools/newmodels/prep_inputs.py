"""Rectified RGB left/right pairs of the /comparison frames, for trying new stereo models offline.  usage: prep_inputs.py <walk_dir> <out.npz> <ids...>
out.npz: ids (N,), left (N,492,656,3) uint8 RGB, right (N,492,656,3) uint8 RGB (both rectified, as the vest sees them), f, B, y0, y1."""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from nav.depth import StereoDepth
wd, out, ids = sys.argv[1].rstrip("/"), sys.argv[2], [int(x) for x in sys.argv[3:]]
sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); L = []; R = []
for i in ids:
    l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg")); L.append(cv2.cvtColor(l, cv2.COLOR_BGR2RGB)); R.append(cv2.cvtColor(r, cv2.COLOR_BGR2RGB))
np.savez(out, ids=np.array(ids), left=np.stack(L), right=np.stack(R), f=sd.f, B=sd.B, y0=sd.y0, y1=sd.y1); print("saved", len(ids), L[0].shape, sd.f, sd.B, sd.y0, sd.y1)
