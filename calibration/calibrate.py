#!/usr/bin/env python3
"""Stereo calibration from captured pairs (captures/calib/left####.png, right####.png).
Usage: python3 calibrate.py [--drop-worst N]
Outputs: calibration/stereo_calib.npz (+ .yaml) with K1,D1,K2,D2,R,T,R1,R2,P1,P2,Q."""
import os, sys, glob, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import config as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--drop-worst", type=int, default=0, help="drop N worst pairs by reprojection error, recalibrate")
args = ap.parse_args()

dirp = os.path.join(ROOT, C.DATA_DIR)
lf, rf = sorted(glob.glob(f"{dirp}/left*.png")), sorted(glob.glob(f"{dirp}/right*.png"))
assert lf and len(lf) == len(rf), f"need matching pairs, found {len(lf)} left / {len(rf)} right"

objp = np.zeros((C.PATTERN[0] * C.PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:C.PATTERN[0], 0:C.PATTERN[1]].T.reshape(-1, 2) * C.SQUARE_MM

obj, pl, pr, names, size = [], [], [], [], None
for a, b in zip(lf, rf):
    ga, gb = (cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in (a, b))
    size = ga.shape[::-1]
    oka, ca = cv2.findChessboardCornersSB(ga, C.PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    okb, cb = cv2.findChessboardCornersSB(gb, C.PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if oka and okb:
        obj.append(objp); pl.append(ca); pr.append(cb); names.append(os.path.basename(a)[4:8])
    else:
        print("skip (board not found):", os.path.basename(a))
print(f"{len(obj)} usable pairs, image size {size}")
assert len(obj) >= 10, "need at least 10 good pairs (aim for 25+)"


def run(obj, pl, pr):
    rl, K1, D1, _, _ = cv2.calibrateCamera(obj, pl, size, None, None)
    rr, K2, D2, _, _ = cv2.calibrateCamera(obj, pr, size, None, None)
    crit = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 200, 1e-7)
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj, pl, pr, K1, D1, K2, D2, size, criteria=crit, flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    return rl, rr, rms, K1, D1, K2, D2, R, T


def per_pair_err(K1, D1, K2, D2, R, T, obj, pl, pr):
    errs = []
    for o, a, b in zip(obj, pl, pr):
        _, rv, tv = cv2.solvePnP(o, a, K1, D1)
        Rl, _ = cv2.Rodrigues(rv)
        pa, _ = cv2.projectPoints(o, rv, tv, K1, D1)
        Rr, tr = R @ Rl, R @ tv + T
        pb, _ = cv2.projectPoints(o, cv2.Rodrigues(Rr)[0], tr, K2, D2)
        errs.append(np.sqrt(0.5 * (np.mean(np.sum((pa - a) ** 2, -1)) + np.mean(np.sum((pb - b) ** 2, -1)))))
    return np.array(errs)


rl, rr, rms, K1, D1, K2, D2, R, T = run(obj, pl, pr)
errs = per_pair_err(K1, D1, K2, D2, R, T, obj, pl, pr)
if args.drop_worst:
    keep = np.argsort(errs)[:-args.drop_worst]
    print("dropping:", [names[i] for i in np.argsort(errs)[-args.drop_worst:]])
    obj, pl, pr = ([x[i] for i in keep] for x in (obj, pl, pr))
    rl, rr, rms, K1, D1, K2, D2, R, T = run(obj, pl, pr)
    errs = per_pair_err(K1, D1, K2, D2, R, T, obj, pl, pr)

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

# epipolar check: after rectification matched corners should share the same row
ey = []
for a, b in zip(pl, pr):
    ua = cv2.undistortPoints(a, K1, D1, R=R1, P=P1).reshape(-1, 2)
    ub = cv2.undistortPoints(b, K2, D2, R=R2, P=P2).reshape(-1, 2)
    ey.append(np.abs(ua[:, 1] - ub[:, 1]))
ey = np.concatenate(ey)
baseline = float(np.linalg.norm(T))

print("\n=== RESULTS ===")
print(f"stereo RMS reprojection error : {rms:.3f} px   (good < 0.5, acceptable < 1.0)")
print(f"rectified epipolar error      : mean {ey.mean():.3f} px, max {ey.max():.3f} px (good < 0.5 mean)")
print(f"baseline |T|                  : {baseline:.2f} mm   (spec: 60 mm)")
print(f"focal length fx (left, right) : {K1[0,0]:.1f}, {K2[0,0]:.1f} px   (expected ~1161 @1640x1232)")
print(f"principal point left          : ({K1[0,2]:.1f}, {K1[1,2]:.1f})  image centre ({size[0]/2:.0f}, {size[1]/2:.0f})")
print("worst pairs:", [(names[i] if len(names)==len(errs) else i, round(float(errs[i]), 2)) for i in np.argsort(errs)[-3:]])
if not (50 < baseline < 70): print("WARNING: baseline far from 60 mm - check SQUARE_MM, LEFT/RIGHT mapping, board flatness")

out = os.path.join(os.path.dirname(__file__), "stereo_calib.npz")
np.savez(out, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
         size=np.array(size), rms=rms, baseline_mm=baseline)
fs = cv2.FileStorage(out.replace(".npz", ".yaml"), cv2.FILE_STORAGE_WRITE)
for k, v in dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q).items(): fs.write(k, v)
fs.release()
print("saved", out)
