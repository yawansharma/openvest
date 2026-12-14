"""Web page /review: look at the false positives, false negatives and true positives of every recorded walk (built by tools/build_review.py)."""
import os, re, json, threading
REVIEW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "review")
_lock = threading.Lock()

def index_json():
    p = os.path.join(REVIEW, "index.json")
    if not os.path.exists(p): return json.dumps({"walks": [], "marks": {}, "missing": True}).encode()
    d = json.load(open(p)); d["marks"] = marks(); return json.dumps(d).encode()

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

def image_path(walk, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", walk or "") or not re.fullmatch(r"(TP|FP|FN)_\d{6}\.jpg", name or ""): return None
    p = os.path.join(REVIEW, walk, name); return p if os.path.exists(p) else None

PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Review: false positives / negatives</title>
<style>
body{margin:0;background:#0d1117;color:#e6edf3;font:14px system-ui,sans-serif}header{display:flex;gap:10px;align-items:center;padding:8px 12px;background:#161b22;border-bottom:1px solid #30363d;flex-wrap:wrap;position:sticky;top:0;z-index:5}
a{color:#58a6ff}button,select{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:5px 10px;cursor:pointer}button.on{background:#1f6feb;border-color:#1f6feb}
.TP{color:#3fb950}.FP{color:#f85149}.FN{color:#ffa657}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:8px;padding:10px}
.card{background:#161b22;border:1px solid #30363d;border-radius:6px;overflow:hidden;cursor:pointer}.card img{width:100%;display:block}.card div{padding:3px 6px;font-size:12px;color:#8b949e}
#sum{padding:6px 12px;color:#8b949e;font-size:13px}table{border-collapse:collapse;margin:6px 12px}td,th{padding:2px 10px;text-align:right;border-bottom:1px solid #21262d;font-size:12px}td:first-child,th:first-child{text-align:left}
#modal{display:none;position:fixed;inset:0;background:#000d;z-index:10;overflow:auto}#modal .in{max-width:1100px;margin:20px auto;background:#161b22;padding:12px;border-radius:8px}#modal img{max-width:100%}
.row{display:flex;gap:8px;flex-wrap:wrap}.row img{width:49%}.mk{outline:2px solid #d29922}
</style></head><body>
<header><b>Review</b><span id=cls></span><select id=sc><option value="">all scenarios</option></select><select id=wk><option value="">all walks</option></select>
<select id=mf><option value="">all frames</option><option value=m>only my marks</option><option value=u>only unmarked</option></select><span style="flex:1"></span><a href="/">Dashboard</a> <a href="/record">Recorder</a></header>
<div id=sum></div><div id=tbl></div><div id=grid></div>
<div id=modal><div class=in><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><b id=mt></b><span style="flex:1"></span>
<button onclick="mark('1')">Real obstacle here</button><button onclick="mark('0')">No obstacle here</button><button onclick="mark('clear')">Clear my mark</button><button onclick="closeM()">Close</button></div>
<p id=mi style="color:#8b949e"></p><img id=big><div class=row><div style="width:49%">left camera<img id=raw style="width:100%"></div><div style="width:49%">right camera<img id=rawr style="width:100%"></div></div></div></div>
<script>
const $=id=>document.getElementById(id);let D=null,sel=new Set(['FP','FN','TP']),cur=null;
function eff(w,x){const m=D.marks[w+':'+x.i];if(m===undefined)return x.cls;return x.sound?(m?'TP':'FP'):(m?'FN':'TN')}
async function load(){D=await (await fetch('/review/index')).json();if(D.missing){$('sum').textContent='No review data yet: run  python3 -I tools/build_review.py';return}
 const sc=[...new Set(D.walks.map(w=>w.scenario))];sc.forEach(s=>$('sc').add(new Option(s,s)));D.walks.forEach(w=>$('wk').add(new Option(w.walk.slice(9)+' ('+w.scenario+')',w.walk)));
 $('cls').innerHTML=['FP','FN','TP'].map(c=>`<button id=b${c} class="on ${c}" onclick="tg('${c}')">${c}</button>`).join('');draw()}
function tg(c){sel.has(c)?sel.delete(c):sel.add(c);$('b'+c).classList.toggle('on',sel.has(c));draw()}
['sc','wk','mf'].forEach(i=>$(i).onchange=draw);
function draw(){let n={TP:0,FP:0,FN:0,TN:0},rows='',cards='';const S=$('sc').value,Wk=$('wk').value,MF=$('mf').value;
 D.walks.forEach(w=>{if(S&&w.scenario!==S)return;if(Wk&&w.walk!==Wk)return;let c=w.counts;for(const k in c)n[k]+=c[k];
  rows+=`<tr><td>${w.walk.slice(9)} <span style="color:#8b949e">${w.scenario}</span></td><td>${w.frames}</td><td class=TP>${c.TP}</td><td class=FP>${c.FP}</td><td class=FN>${c.FN}</td><td>${w.reference}</td></tr>`;
  w.items.forEach(x=>{const e=eff(w.walk,x),mk=D.marks[w.walk+':'+x.i]!==undefined;if(!sel.has(e))return;if(MF==='m'&&!mk)return;if(MF==='u'&&mk)return;
   cards+=`<div class="card ${mk?'mk':''}" onclick="openM('${w.walk}',${x.i})"><img loading=lazy src="/review/img?w=${w.walk}&f=${x.img}"><div><b class=${e}>${e}</b> #${x.i} ${x.sound?(x.dist+' m, pos '+x.pos):'no sound'} ${mk?'(marked)':''}</div></div>`})});
 const pr=n.TP+n.FP?(100*n.TP/(n.TP+n.FP)).toFixed(0)+'%':'-',rc=n.TP+n.FN?(100*n.TP/(n.TP+n.FN)).toFixed(0)+'%':'-';
 $('sum').innerHTML=`frames in view: <b>${n.TP+n.FP+n.FN+n.TN}</b> &nbsp; <span class=TP>TP ${n.TP}</span> &nbsp; <span class=FP>FP ${n.FP}</span> &nbsp; <span class=FN>FN ${n.FN}</span> &nbsp; precision ${pr} &nbsp; recall ${rc} &nbsp;<span style="font-size:12px"> (counts are automatic; thumbnails show every FP/FN and up to 40 TP per walk, up to 160 each. Green outline = reference obstacle, red = pixels that made the sound.)</span>`;
 $('tbl').innerHTML='<table><tr><th>walk</th><th>frames</th><th>TP</th><th>FP</th><th>FN</th><th>reference</th></tr>'+rows+'</table>';$('grid').innerHTML=cards}
function openM(w,i){cur={w,i};const x=D.walks.find(a=>a.walk===w).items.find(a=>a.i===i);$('mt').textContent=w.slice(9)+' #'+i+'  '+eff(w,x);
 $('mi').textContent=(x.sound?'sound '+x.dist+' m, position '+x.pos:'no sound')+'; reference says '+(x.ref?'obstacle':'clear')+'. Mark what is really in front of the camera.';
 $('big').src='/review/img?w='+w+'&f='+x.img;$('raw').src='/rec/frame?dir='+w+'&i='+i+'&cam=left';$('rawr').src='/rec/frame?dir='+w+'&i='+i+'&cam=right';$('modal').style.display='block'}
function closeM(){$('modal').style.display='none'}
async function mark(t){await fetch(`/review/mark?w=${cur.w}&i=${cur.i}&truth=${t}`);D.marks=(await (await fetch('/review/index')).json()).marks;closeM();draw()}
load();
</script></body></html>"""
