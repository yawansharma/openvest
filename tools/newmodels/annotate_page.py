"""Annotation page for ONE walk: shows what the live detector said for each frame; you mark the true answer (stairs / no stairs / unsure); TP/FP/FN/TN and the accuracy are recomputed live.
usage: annotate_page.py <walk>   -> captures/comparison/annotate_<id>.html + annot_<id>_<frame>.jpg thumbnails (+ captures/stairs_depth/live_<walk>.json)"""
import os, sys, json, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import today_section as TS
from today_section import C, D, T, meta
w = sys.argv[1]; sid = w[9:]; m = meta(w)
if not os.path.exists(f"{D}/live_{w}.json") or "--replay" in sys.argv:
    from nav.depth import StereoDepth
    from nav.stairs import StairDetector
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); TS.run_walk(w, sd, StairDetector(sd))
res = json.load(open(f"{D}/live_{w}.json")); fr = []
for r in res:
    im = cv2.imread(f"{T}/{w}/left/{r['i']:06d}.jpg"); cv2.imwrite(f"{C}/annot_{sid}_{r['i']}.jpg", cv2.resize(im, (410, 308), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
    fr.append(dict(i=r["i"], t=r["t"], p=round(r["p"], 2), on=int(bool(r["on"])), dir=r["dir"] or ""))
DATA = json.dumps(dict(walk=w, sid=sid, scenario=m["scenario"], frames=fr))
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Annotate staircase frames</title>
<style>body{font:14px system-ui;background:#111;color:#ddd;margin:0;padding:0 12px 60px}h1{color:#fff;font-size:20px}.bar{position:sticky;top:0;background:#111e;backdrop-filter:blur(4px);padding:8px 0;z-index:5;border-bottom:1px solid #333}
button,select,input{background:#252525;color:#ddd;border:1px solid #444;border-radius:5px;padding:5px 10px;font:inherit;cursor:pointer}button:hover{background:#333}input{width:64px;cursor:text}
.note{background:#1c2430;padding:9px;border-radius:6px;margin:8px 0;line-height:1.45}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin-top:10px}.c{background:#1b1b1b;border:3px solid #333;border-radius:7px;overflow:hidden}.c img{width:100%;display:block;cursor:zoom-in}
.c .m{padding:5px 7px;font-size:12.5px;display:flex;justify-content:space-between;gap:6px;align-items:center}.c .b{display:flex;gap:4px;padding:0 6px 7px}.c .b button{flex:1;padding:5px 2px;font-size:12.5px}.c .b button.on{outline:2px solid #fff}
.TP{border-color:#50c850}.FP{border-color:#e63c3c}.FN{border-color:#f58c1e}.TN{border-color:#555}.Q{border-color:#3c78c8}.U{border-color:#333}
.tag{border-radius:4px;padding:1px 7px;font-weight:700;color:#000}.tag.TP{background:#50c850}.tag.FP{background:#e63c3c}.tag.FN{background:#f58c1e}.tag.TN{background:#777}.tag.Q{background:#3c78c8}.tag.U{background:#333;color:#aaa}
#big{display:none;position:fixed;inset:0;background:#000d;z-index:9;align-items:center;justify-content:center}#big img{max-width:96vw;max-height:96vh}.sum span{margin-right:14px}</style>
<h1>Staircase frames: mark the true answer</h1>
<div class=note>Walk <b id=wn></b> (recorded as <b id=sc></b>). The detector's answer is shown on each frame (<b>says STAIRS</b> / <b>says none</b>). Mark what is <b>really</b> in front of the camera: <b>Stairs</b>, <b>No stairs</b> or <b>Unsure</b>. The result then follows by itself: says stairs + stairs = <b>TP</b>; says stairs + none = <b>FP</b> (false alarm); says none + stairs = <b>FN</b> (missed); says none + none = <b>TN</b>. Unsure frames are not counted. No earlier labels are used: every frame starts unmarked. Marks are saved in this browser as you go; press <b>Download</b> to export them.</div>
<div class=bar><div class=sum id=sum></div><div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:8px;align-items:center">
Show: <select id=flt><option value=all>all frames</option><option value=U>not marked yet</option><option value=says>detector says STAIRS</option><option value=none>detector says none</option><option value=TP>TP</option><option value=FP>FP</option><option value=FN>FN</option><option value=TN>TN</option><option value=Q>unsure</option></select>
Mark range: frames <input id=ra type=number min=1> to <input id=rb type=number min=1> as <button data-r=1>Stairs</button><button data-r=0>No stairs</button><button data-r=-1>Unsure</button>
<button id=dl>Download JSON</button><button id=dc>Download CSV</button><button id=clr>Clear all marks</button></div></div>
<div id=grid></div><div id=big onclick="this.style.display='none'"><img></div>
<script>
const D=__DATA__, KEY='annot_'+D.walk; let T=JSON.parse(localStorage.getItem(KEY)||'{}');
document.getElementById('wn').textContent=D.sid; document.getElementById('sc').textContent=D.scenario;
const out=(f)=>{const t=T[f.i]; if(t===undefined)return 'U'; if(t<0)return 'Q'; return t?(f.on?'TP':'FN'):(f.on?'FP':'TN')};
const save=()=>localStorage.setItem(KEY,JSON.stringify(T));
function summ(){const c={TP:0,FP:0,FN:0,TN:0,Q:0,U:0};D.frames.forEach(f=>c[out(f)]++);const k=c.TP+c.FP+c.FN+c.TN,pc=(a,b)=>b?Math.round(100*a/b)+'%':'n/a';
 document.getElementById('sum').innerHTML=`<span><b>TP</b> ${c.TP}</span><span><b>FP</b> ${c.FP}</span><span><b>FN</b> ${c.FN}</span><span><b>TN</b> ${c.TN}</span><span>unsure ${c.Q}</span><span>unmarked ${c.U}</span><span>accuracy ${pc(c.TP+c.TN,k)}</span><span>precision ${pc(c.TP,c.TP+c.FP)}</span><span>recall ${pc(c.TP,c.TP+c.FN)}</span>`}
function draw(){const g=document.getElementById('grid'),fl=document.getElementById('flt').value;g.innerHTML='';
 D.frames.forEach(f=>{const o=out(f);if(fl!='all'&&!((fl=='says'&&f.on)||(fl=='none'&&!f.on)||fl==o))return;const t=T[f.i];
  const d=document.createElement('div');d.className='c '+o;d.id='f'+f.i;
  d.innerHTML=`<img loading=lazy src="/comparison/annot_${D.sid}_${f.i}.jpg"><div class=m><span>#${f.i} &middot; ${f.t.toFixed(0)} s</span><span>${f.on?'says STAIRS '+(f.dir?f.dir.toUpperCase():''):'says none'} (p=${f.p})</span><span class="tag ${o}">${o=='Q'?'?':o=='U'?'-':o}</span></div>
  <div class=b><button data-v=1 class="${t===1?'on':''}">Stairs</button><button data-v=0 class="${t===0?'on':''}">No stairs</button><button data-v=-1 class="${t===-1?'on':''}">Unsure</button></div>`;
  d.querySelector('img').onclick=e=>{const b=document.getElementById('big');b.firstChild.src=e.target.src.replace('annot_','annot_');b.style.display='flex'};
  d.querySelectorAll('.b button').forEach(b=>b.onclick=()=>{const v=+b.dataset.v;if(T[f.i]===v)delete T[f.i];else T[f.i]=v;save();summ();const y=scrollY;draw();scrollTo(0,y)});g.appendChild(d)});summ()}
document.getElementById('flt').onchange=draw;
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{const a=+document.getElementById('ra').value,z=+document.getElementById('rb').value;if(!a||!z)return alert('enter the first and last frame');for(let i=Math.min(a,z);i<=Math.max(a,z);i++)if(i>=1&&i<=D.frames.length)T[i]=+b.dataset.r;save();draw()});
document.getElementById('clr').onclick=()=>{if(confirm('Remove all marks for this walk?')){T={};save();draw()}};
const dlf=(n,s,ty)=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:ty}));a.download=n;a.click()};
document.getElementById('dl').onclick=()=>dlf('annotations_'+D.sid+'.json',JSON.stringify({walk:D.walk,scenario:D.scenario,note:'1=stairs 0=none -1=unsure; absent=unmarked',marks:T,frames:D.frames.map(f=>({frame:f.i,truth:T[f.i]===undefined?null:T[f.i],detector_on:f.on,detector_dir:f.dir,p:f.p,result:out(f)}))},null,1),'application/json');
document.getElementById('dc').onclick=()=>dlf('annotations_'+D.sid+'.csv','frame,time_s,truth,detector_on,detector_dir,p,result\\n'+D.frames.map(f=>[f.i,f.t,T[f.i]===undefined?'':T[f.i],f.on,f.dir,f.p,out(f)].join(',')).join('\\n'),'text/csv');
draw();
</script>""".replace("__DATA__", DATA)
open(f"{C}/annotate_{sid}.html", "w").write(html)
n = len(fr); on = sum(f["on"] for f in fr); print(sid, n, "frames; detector says stairs on", on, "=", f"{on/n:.0%}")
