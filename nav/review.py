"""Web page /review: look at the false positives, false negatives and true positives of every recorded walk (built by tools/build_review.py)."""
import os, re, json, threading
REVIEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "review")
_lock = threading.Lock()

def _dir(mode): return REVIEW + "_" + mode if mode in ("fusion", "raft") else REVIEW        # raw stereo results, or stereo + neural check ("fusion")

def index_json(mode="raw"):
    p = os.path.join(_dir(mode), "index.json")
    if not os.path.exists(p): return json.dumps({"walks": [], "marks": {}, "gt": {}, "missing": True}).encode()
    d = json.load(open(p)); d["marks"] = marks(); d["gt"] = gts(); d["mode"] = mode; return json.dumps(d).encode()

def marks():
    try: return json.load(open(os.path.join(REVIEW, "marks.json")))
    except Exception: return {}

def set_mark(walk, i, truth):
    """truth: '1' = real obstacle here, '0' = no obstacle, 'clear' = remove the mark."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"\d+", str(i)) or truth not in ("1", "0", "clear"): return False
    with _lock:
        m = marks(); k = f"{walk}:{int(i)}"
        if truth == "clear": m.pop(k, None)
        else: m[k] = int(truth)
        tmp = os.path.join(REVIEW, "marks.json.tmp"); json.dump(m, open(tmp, "w")); os.replace(tmp, os.path.join(REVIEW, "marks.json"))
    return True

def gts():
    try: return json.load(open(os.path.join(REVIEW, "gt.json")))
    except Exception: return {}

def set_gt(walk, i, v):
    """v: 'ok' = the reference (ground truth) is right for this frame, 'bad' = the reference is wrong, 'clear' = remove the verdict."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"\d+", str(i)) or v not in ("ok", "bad", "clear"): return False
    with _lock:
        m = gts(); k = f"{walk}:{int(i)}"
        if v == "clear": m.pop(k, None)
        else: m[k] = v
        tmp = os.path.join(REVIEW, "gt.json.tmp"); json.dump(m, open(tmp, "w")); os.replace(tmp, os.path.join(REVIEW, "gt.json"))
    return True

_ncache = {}
def neural_jpeg(walk, i, plain=False):
    """The neural depth net's picture for one recorded frame (from captures/neural/<walk>.npz): brighter = nearer, white outline = its nearest 25% (what the fusion check uses)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"\d{1,6}", str(i)): return None
    import numpy as np, cv2
    from nav import neuralgate
    p = os.path.join(REVIEW, "..", "neural", walk + ".npz")
    if not os.path.exists(p): return None
    with _lock:
        if walk not in _ncache:
            z = np.load(p); _ncache.clear(); _ncache[walk] = ({int(k): n for n, k in enumerate(z["ids"])}, z["rel"])
        ix, rel = _ncache[walk]
    if int(i) not in ix: return None
    r = rel[ix[int(i)]].astype(np.float32); big = cv2.resize(r, (656, 492), interpolation=cv2.INTER_LINEAR)
    im = cv2.applyColorMap(cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO)
    if not plain: cs, _ = cv2.findContours(neuralgate.near_mask(r).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80]); return buf.tobytes() if ok else None

DEPTH_METHODS = ("sgbm", "raft", "banet_sf", "banet_kitti", "hitnet")      # offline depth maps made by tools/depth_tiles.py (captures/../depth_tiles)
def depth_tile(walk, i, method):
    """Path of one method's small depth-map picture for a recorded frame, or None."""
    if method not in DEPTH_METHODS or not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"\d{1,6}", str(i)): return None
    p = os.path.join(REVIEW, "..", "..", "depth_tiles", walk, f"{method}_{int(i)}.jpg"); return p if os.path.exists(p) else None

def image_path(walk, name, mode="raw"):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"(TP|FP|FN|HID)_\d{6}\.jpg", name or ""): return None
    p = os.path.join(_dir(mode), walk, name); return p if os.path.exists(p) else None

PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Review: false positives / negatives</title>
<style>
body{margin:0;background:#0d1117;color:#e6edf3;font:14px system-ui,sans-serif}header{display:flex;gap:10px;align-items:center;padding:8px 12px;background:#161b22;border-bottom:1px solid #30363d;flex-wrap:wrap;position:sticky;top:0;z-index:5}
a{color:#58a6ff}button,select{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:5px 10px;cursor:pointer}button.on{background:#1f6feb;border-color:#1f6feb}
.TP{color:#3fb950}.FP{color:#f85149}.FN{color:#ffa657}.HID{color:#9aa4ad}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:8px;padding:10px}
.card{background:#161b22;border:1px solid #30363d;border-radius:6px;overflow:hidden;cursor:pointer}.card img{width:100%;display:block}.card div{padding:3px 6px;font-size:12px;color:#8b949e}
#sum{padding:6px 12px;color:#8b949e;font-size:13px}table{border-collapse:collapse;margin:6px 12px}td,th{padding:2px 10px;text-align:right;border-bottom:1px solid #21262d;font-size:12px}td:first-child,th:first-child{text-align:left}
#modal{display:none;position:fixed;inset:0;background:#000d;z-index:10;overflow:auto}#modal .in{max-width:1100px;margin:20px auto;background:#161b22;padding:12px;border-radius:8px}#modal img{max-width:100%}
.row{display:flex;gap:8px;flex-wrap:wrap}.row img{width:49%}.mk{outline:2px solid #d29922}
</style></head><body>
<header><b>Review</b><span id=md></span><span id=cls></span><select id=sc><option value="">all scenarios</option></select><select id=wk><option value="">all walks</option></select>
<select id=mf><option value="">all frames</option><option value=u>only not yet judged</option><option value=g>only ground truth marked wrong</option><option value=k>only ground truth marked correct</option></select><span style="flex:1"></span><a href="/">Dashboard</a> <a href="/record">Recorder</a></header>
<div id=sum></div><div id=tbl></div><div id=grid></div>
<div id=modal><div class=in><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><b id=mt></b><span style="flex:1"></span>
<button onclick="gt('ok')">Ground truth correct</button><button onclick="gt('bad')">Ground truth wrong</button><button onclick="gt('clear')">Clear verdict</button><button onclick="closeM()">Close</button></div>
<p id=mi style="color:#8b949e"></p><img id=big><div class=row><div style="width:49%">left camera<img id=raw style="width:100%"></div><div style="width:49%">right camera<img id=rawr style="width:100%"></div></div>
<p style="color:#8b949e;margin:10px 0 2px">Depth map of every method on this frame (warm = near, cold = far, dark = no value; 0.4 m red to 5 m blue). Offline tests; only the first is what the vest uses.</p><div class=row id=dm></div></div></div>
<script>
const $=id=>document.getElementById(id);let D=null,sel=new Set(['FP','FN','TP']),cur=null,MODE=location.hash=='#fusion'?'fusion':(location.hash=='#raft'?'raft':'raw');
function eff(w,x){if(x.cls=='HID')return 'HID';const k=w+':'+x.i,m=D.marks[k],g=D.gt[k],rt=(x.cls=='TP'||x.cls=='FN');
 if(m===undefined&&g===undefined)return x.cls;const t=m!==undefined?!!m:(g=='bad'?!rt:rt);return x.sound?(t?'TP':'FP'):(t?'FN':'TN')}
function setMode(m){MODE=m;location.hash=m=='fusion'?'#fusion':(m=='raft'?'#raft':'');load()}
async function load(){D=await (await fetch('/review/index?mode='+MODE)).json();
 $('md').innerHTML=[['raw','Raw stereo'],['fusion','Fusion (stereo + neural check)'],['raft','RAFT-Stereo (offline test)']].map(a=>`<button class="${MODE==a[0]?'on':''}" onclick="setMode('${a[0]}')">${a[1]}</button>`).join('');
 if(D.missing){$('sum').textContent=MODE!='raw'?'No review data for this mode yet (still being built).':'No review data yet: run  python3 -I tools/build_review.py';$('tbl').innerHTML='';$('grid').innerHTML='';return}
 $('sc').length=1;$('wk').length=1;const sc=[...new Set(D.walks.map(w=>w.scenario))];sc.forEach(s=>$('sc').add(new Option(s,s)));D.walks.forEach(w=>$('wk').add(new Option(w.walk.slice(9)+' ('+w.scenario+')',w.walk)));
 $('cls').innerHTML=['FP','FN','TP','HID'].map(c=>`<button id=b${c} class="${c=='HID'?'':'on '}${c}" onclick="tg('${c}')">${c=='HID'?'Hidden (blurred)':c}</button>`).join('');draw()}
function tg(c){sel.has(c)?sel.delete(c):sel.add(c);$('b'+c).classList.toggle('on',sel.has(c));draw()}
['sc','wk','mf'].forEach(i=>$(i).onchange=draw);
function draw(){let n={TP:0,FP:0,FN:0,TN:0,HID:0},rows='',cards='';const S=$('sc').value,Wk=$('wk').value,MF=$('mf').value;
 D.walks.forEach(w=>{if(S&&w.scenario!==S)return;if(Wk&&w.walk!==Wk)return;let c=w.counts;for(const k in c)n[k]+=c[k];
  rows+=`<tr><td>${w.walk.slice(9)} <span style="color:#8b949e">${w.scenario}</span></td><td>${w.frames}</td><td class=TP>${c.TP}</td><td class=FP>${c.FP}</td><td class=FN>${c.FN}</td><td class=HID>${c.HID||0}</td><td>${w.reference}</td></tr>`;
  w.items.forEach(x=>{const e=eff(w.walk,x),mk=D.marks[w.walk+':'+x.i]!==undefined;if(!sel.has(e))return;const gv=D.gt[w.walk+':'+x.i];if(MF==='u'&&(mk||gv))return;if(MF==='g'&&gv!=='bad')return;if(MF==='k'&&gv!=='ok')return;
   cards+=`<div class="card ${mk?'mk':''}" style="${D.gt[w.walk+':'+x.i]=='bad'?'border-color:#f85149':D.gt[w.walk+':'+x.i]=='ok'?'border-color:#3fb950':''}" onclick="openM('${w.walk}',${x.i})"><img loading=lazy src="/review/img?w=${w.walk}&f=${x.img}&mode=${MODE}"><div><b class=${e}>${e}</b> #${x.i} ${x.cls=='HID'?'blurred - no detection':x.sound?(x.dist+' m, pos '+x.pos):'no sound'} ${mk?'(marked)':''}</div></div>`})});
 const pr=n.TP+n.FP?(100*n.TP/(n.TP+n.FP)).toFixed(0)+'%':'-',rc=n.TP+n.FN?(100*n.TP/(n.TP+n.FN)).toFixed(0)+'%':'-';
 $('sum').innerHTML=`frames in view: <b>${n.TP+n.FP+n.FN+n.TN+n.HID}</b> &nbsp; <span class=TP>TP ${n.TP}</span> &nbsp; <span class=FP>FP ${n.FP}</span> &nbsp; <span class=FN>FN ${n.FN}</span> &nbsp; <span class=HID>Hidden ${n.HID}</span> &nbsp; precision ${pr} &nbsp; recall ${rc} &nbsp;<span style="font-size:12px"> (counts are automatic; thumbnails show every FP/FN and up to 40 TP per walk, up to 160 each. Green outline = reference obstacle, red = pixels that made the sound.)</span>`;
 $('tbl').innerHTML='<table><tr><th>walk</th><th>frames</th><th>TP</th><th>FP</th><th>FN</th><th>Hidden</th><th>reference</th></tr>'+rows+'</table>';$('grid').innerHTML=cards}
function openM(w,i){cur={w,i};const x=D.walks.find(a=>a.walk===w).items.find(a=>a.i===i);$('mt').textContent=w.slice(9)+' #'+i+'  '+eff(w,x);
 $('mi').textContent=(x.sound?'sound '+x.dist+' m, position '+x.pos:'no sound')+'; reference (ground truth) says '+((x.cls=='TP'||x.cls=='FN')?'obstacle':'clear')+(D.gt[w+':'+i]?' - you marked it '+(D.gt[w+':'+i]=='ok'?'CORRECT':'WRONG'):'')+(w.startsWith('20261212_')?' (hand-labelled walk: the label is for the whole frame - an obstacle roughly 0.7-0.9 m ahead - so there is no green outline)':'')+'. Is that right? Press Ground truth correct or wrong above.';
 $('big').src='/review/img?w='+w+'&f='+x.img+'&mode='+MODE;$('raw').src='/rec/frame?dir='+w+'&i='+i+'&cam=left';$('rawr').src='/rec/frame?dir='+w+'&i='+i+'&cam=right';$('dm').innerHTML=[['sgbm','Vest stereo (SGBM)'],['raft','RAFT-Stereo'],['banet_sf','BANet-2D (SceneFlow weights)'],['banet_kitti','BANet-2D (KITTI weights)'],['hitnet','HITNet (TinyHITNet port)'],['dav2','Depth Anything V2 small (relative: bright = near, not metres)']].map(a=>`<div style="width:32%" class=dmw>${a[1]}<img style="width:100%" src="${a[0]=='dav2'?'/review/neural?plain=1&w='+w+'&i='+i:'/review/depth?w='+w+'&i='+i+'&m='+a[0]}" onerror="this.parentNode.style.display='none'"></div>`).join('');$('modal').style.display='block'}
function closeM(){$('modal').style.display='none'}
async function gt(v){await fetch(`/review/gt?w=${cur.w}&i=${cur.i}&v=${v}`);D.gt=(await (await fetch('/review/index?mode='+MODE)).json()).gt;closeM();draw()}
async function mark(t){await fetch(`/review/mark?w=${cur.w}&i=${cur.i}&truth=${t}`);D.marks=(await (await fetch('/review/index?mode='+MODE)).json()).marks;closeM();draw()}
load();
</script></body></html>"""


def comparison_file(name):
    """Static pictures for the /comparison page (RAFT on Hailo vs PC): captures/comparison/<name>; only plain file names, nothing outside that folder."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "comparison")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name or "") or ".." in name: return None
    fp = os.path.join(d, name); return fp if os.path.isfile(fp) else None


COMPARISON_TYPES = {".html": "text/html; charset=utf-8", ".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json", ".mp4": "video/mp4"}
