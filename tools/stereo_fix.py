"""Stereo matching that tolerates a sideways shift between the left and right pictures (cameras not exactly simultaneous, vest turning).
Plain SGBM only searches disparity >= 0, so when the whole picture is shifted the far trees have no valid match in range and get forced onto a wrong, near one.
Here: search from -MINNEG to +nd, estimate the shift from the far end of what was matched, remove it.  Returns disparity (px), shift (px)."""
import numpy as np, cv2
MINNEG, PCT, GATE = 32, 10.0, 2.0
def sgbm_fixed(gl, gr, nd=80, bs=5, sideways=True):
    mind = -MINNEG; n = int(np.ceil((nd + MINNEG) / 16.0)) * 16
    m = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=n, blockSize=bs, P1=8*bs*bs, P2=32*bs*bs, uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(gl, gr).astype(np.float32) / 16.0; d[d <= mind] = np.nan; shift = 0.0
    if sideways and np.isfinite(d).sum() > 2000:
        p = float(np.nanpercentile(d, PCT))
        if p < -GATE: shift = p                      # a real scene never has disparity < 0 (nothing is beyond infinity), so the far end of the picture should sit at ~0
    return d - shift, shift


def sgbm_fixed_wls(gl, gr, guide_bgr, nd=80, bs=5, lam=8000.0, sigma=1.5):
    """Same, plus the edge-aware smoothing (WLS, needs opencv-contrib). The shift is measured on the matcher's own output BEFORE the smoothing fills holes. Returns (disp, shift)."""
    mind = -MINNEG; n = int(np.ceil((nd + MINNEG) / 16.0)) * 16
    m = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=n, blockSize=bs, P1=8*bs*bs, P2=32*bs*bs, uniquenessRatio=10, speckleWindowSize=80, speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    dl = m.compute(gl, gr); dr = cv2.ximgproc.createRightMatcher(m).compute(gr, gl)
    raw = dl.astype(np.float32) / 16.0; raw[raw <= mind] = np.nan; shift = 0.0
    if np.isfinite(raw).sum() > 2000:
        p = float(np.nanpercentile(raw, PCT))
        if p < -GATE: shift = p
    w = cv2.ximgproc.createDisparityWLSFilter(m); w.setLambda(lam); w.setSigmaColor(sigma)
    d = w.filter(dl, guide_bgr, disparity_map_right=dr).astype(np.float32) / 16.0
    return d - shift, shift
