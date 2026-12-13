"""Stereo calibration capture page (/calibrate).  Shows both RAW camera views with the checkerboard detected live, and saves
full-resolution pairs (only when the board is found in BOTH, with the same detector calibration/calibrate.py uses) into captures/calib/.
Solve afterwards from a shell:  python3 calibration/calibrate.py --drop-worst 3   then restart the nav service."""
import os, time, glob, threading
import numpy as np, cv2

PATTERN = (9, 6)
DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "captures", "calib"))
TARGET = 30


class Calib:
    def __init__(self):
        self.want, self.done, self.res = threading.Event(), threading.Event(), None
        self.lock = threading.Lock(); self.msg = "ready"; self.busy = False
        os.makedirs(DIR, exist_ok=True)
        self.cover = np.zeros((3, 3), int)            # where the board has been (3x3 grid of the left image)
        self.sizes = []                                # board width as fraction of the image (distance variety)
        self.n = len(glob.glob(os.path.join(DIR, "left*.png")))

    def preview(self, pair):
        """side-by-side raw views with live board detection (low-res, quick)."""
        l, r = pair; out, found = [], []
        for im in (l, r):
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); v = im.copy()
            ok, c = cv2.findChessboardCorners(g, PATTERN, cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok: cv2.drawChessboardCorners(v, PATTERN, c, ok)
            found.append(bool(ok)); out.append(v)
        both = np.hstack(out); h = both.shape[0]
        txt = "board: LEFT %s  RIGHT %s" % tuple("yes" if f else "no" for f in found)
        cv2.rectangle(both, (0, 0), (both.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(both, txt + ("   -> press Capture" if all(found) else ""), (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if all(found) else (0, 200, 255), 2)
        return cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def grab(self):
        """called from the HTTP thread: asks the capture thread for a full-res pair, verifies the board, saves it."""
        with self.lock:
            if self.busy: return False, "busy"
            self.busy = True
        try:
            self.done.clear(); self.res = None; self.want.set()
            if not self.done.wait(4.0) or self.res is None: self.want.clear(); return False, "camera did not deliver a full-resolution frame"
            ml, mr = self.res; t = time.time(); pts = []
            for g in (ml, mr):
                ok, c = cv2.findChessboardCornersSB(g, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
                if not ok: return False, "board not found in %s image at full resolution (hold it flatter / closer / better lit)" % ("LEFT" if g is ml else "RIGHT")
                pts.append(c.reshape(-1, 2))
            W = ml.shape[1]; H = ml.shape[0]
            cx, cy = pts[0].mean(0); w = (pts[0][:, 0].max() - pts[0][:, 0].min()) / W
            self.cover[min(2, int(cy / H * 3)), min(2, int(cx / W * 3))] += 1; self.sizes.append(round(float(w), 2))
            i = self.n; cv2.imwrite(os.path.join(DIR, f"left{i:04d}.png"), ml); cv2.imwrite(os.path.join(DIR, f"right{i:04d}.png"), mr); self.n += 1
            return True, f"saved pair {self.n} ({time.time()-t:.1f} s to verify)"
        finally:
            self.busy = False

    def undo(self):
        with self.lock:
            if self.n == 0: return False, "nothing to undo"
            self.n -= 1
            for s in ("left", "right"):
                try: os.remove(os.path.join(DIR, f"{s}{self.n:04d}.png"))
                except FileNotFoundError: pass
            if self.sizes: self.sizes.pop()
            return True, "removed last pair (coverage map is approximate after undo)"

    def status(self):
        s = sorted(self.sizes)
        hint = []
        if self.n < 12: hint.append("keep going: aim for %d+ pairs" % TARGET)
        empty = [("top", "middle", "bottom")[r] + "-" + ("left", "centre", "right")[c] for r in range(3) for c in range(3) if self.cover[r, c] == 0]
        if self.n >= 4 and empty: hint.append("board not yet seen in: " + ", ".join(empty[:5]))
        if self.n >= 4 and s and (s[-1] - s[0] < 0.2): hint.append("vary the distance (near AND far) and TILT the board")
        return {"n": self.n, "target": TARGET, "cover": self.cover.tolist(), "hint": hint or ["coverage looks good - run the solver"]}


PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Stereo calibration</title><style>
:root{--bg:#0f1720;--card:#18232f;--line:#2a3948;--fg:#e8eef4;--mut:#8fa3b5}*{box-sizing:border-box}body{margin:auto;max-width:900px;background:var(--bg);color:var(--fg);font:16px system-ui,sans-serif;padding:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;margin-bottom:12px}button{font:inherit;border-radius:8px;border:1px solid var(--line);background:#1f6f3a;color:#fff;padding:14px 18px;cursor:pointer}
button.g{background:#223142}button:disabled{opacity:.4}img{width:100%;border-radius:6px;display:block}a{color:#58a6ff}.mut{color:var(--mut);font-size:14px}
table{border-collapse:collapse}td{width:44px;height:34px;text-align:center;border:1px solid var(--line)}#msg{font-weight:700;margin-left:10px}</style></head><body>
<h1 style="font-size:18px">Stereo calibration &middot; <a href="/record">recorder</a> &middot; <a href="/">dashboard</a></h1>
<div class=card><img id=pv src="/calib/preview"><div class=mut>Raw left | right camera. Hold the printed 9x6 checkerboard flat in BOTH views (corners get coloured lines).</div></div>
<div class=card><button id=bCap>Capture pair</button> <button class=g id=bUndo>Undo last</button><span id=msg></span>
<div style="margin-top:10px"><b id=n>0</b> / <span id=tg>30</span> pairs &nbsp; <span class=mut id=hint></span></div>
<table id=cov style="margin-top:8px"></table><div class=mut>numbers = captures with the board centred in that part of the left image</div></div>
<div class=card class=mut>Tips: board flat (tape it to a book), whole board visible in both views, hold still ~1 s before pressing Capture. Vary distance (about 0.4 to 1.5 m), tilt it left/right/up/down about 20-40 degrees, and put it in all 9 image regions. 25-30 pairs.</div>
<script>
const $=id=>document.getElementById(id);let busy=false;
function refresh(){if(!busy)$('pv').src='/calib/preview?'+Date.now()}
$('pv').onload=()=>setTimeout(refresh,250);$('pv').onerror=()=>setTimeout(refresh,1500);
async function st(){try{const s=await(await fetch('/calib/status')).json();$('n').textContent=s.n;$('tg').textContent=s.target;$('hint').textContent=s.hint.join(' · ');
$('cov').innerHTML=s.cover.map(r=>'<tr>'+r.map(v=>`<td style="background:${v?'#1f6f3a':'transparent'}">${v||''}</td>`).join('')+'</tr>').join('')}catch(e){}}
$('bCap').onclick=async()=>{busy=true;$('bCap').disabled=true;$('msg').textContent='capturing + checking (a few seconds)...';
 try{const r=await fetch('/calib/grab');const t=await r.text();$('msg').textContent=t;$('msg').style.color=r.ok?'#3fb950':'#f85149'}catch(e){$('msg').textContent='request failed'}
 busy=false;$('bCap').disabled=false;st();refresh()};
$('bUndo').onclick=async()=>{const t=await(await fetch('/calib/undo')).text();$('msg').textContent=t;st()};
st();setInterval(st,3000);
</script></body></html>"""
