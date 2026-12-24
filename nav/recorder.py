"""Walk recorder: saves the raw stereo pairs + every decision the pipeline made, so a walk can be replayed offline
(tools/replay.py) through the SAME code to count false alarms and misses.  Controlled from the web page /record.

Design rules
- Never slow the safety loop: the pipeline only does a non-blocking queue put; JPEG encoding + disk writes run in a
  low-priority writer thread.  If the writer falls behind, frames are DROPPED and COUNTED (shown on the page), never queued without limit.
- Fail loudly: disk nearly full or writer errors stop the recording and show up in the status."""
import os, json, time, queue, threading, re
import cv2

ROOT = os.path.join(os.path.dirname(__file__), "..", "captures", "walks")
QMAX = 24                       # ~50 MB of raw frames at most
MIN_FREE_GB = 2.0
JPEG_Q = 95
LABELS = ("obstacle_ahead", "obstacle_left", "obstacle_right", "passing_beside", "clear_walk", "note")
SCENARIOS = ("clear_indoor", "obstacle_ahead", "pass_beside", "mixed", "left_obstacles", "right_obstacles", "center_obstacles", "stairs_up", "stairs_down")


def _num(o):
    try: return float(o)
    except Exception: return str(o)


def safe(s, default="walk"):
    s = re.sub(r"[^A-Za-z0-9_-]", "", s or "")[:40]
    return s or default


class Recorder:
    def __init__(self, meta_fn=None):
        self.lock = threading.Lock()
        self.state = "idle"                       # idle | recording | paused
        self.dir, self.name, self.scenario = None, "", ""
        self.n_saved = self.n_dropped = self.n_seen = 0
        self.t_start = self.t_active = 0.0        # t_active accumulates only while recording (not paused)
        self.t_resume = 0.0
        self.error = ""
        self.q = queue.Queue(QMAX)
        self.marks = []
        self.meta_fn = meta_fn or (lambda: {})
        self.bytes = 0
        threading.Thread(target=self._writer, daemon=True).start()

    # ---- control (HTTP thread) ----
    def start(self, name, scenario):
        with self.lock:
            if self.state != "idle": return False, "already " + self.state
            free = self._free_gb()
            if free < MIN_FREE_GB: return False, f"only {free:.1f} GB free"
            self.name, self.scenario = safe(name), (scenario if scenario in SCENARIOS else "mixed")
            self.dir = os.path.abspath(os.path.join(ROOT, time.strftime("%Y%m%d_%H%M%S") + "_" + self.name))
            os.makedirs(os.path.join(self.dir, "left")); os.makedirs(os.path.join(self.dir, "right"))
            self.n_saved = self.n_dropped = self.n_seen = 0; self.bytes = 0
            self.marks, self.error = [], ""
            self.t_start = self.t_resume = time.time(); self.t_active = 0.0
            self._decisions = open(os.path.join(self.dir, "decisions.jsonl"), "w")
            self._write_meta(done=False)
            self.state = "recording"
            return True, self.dir

    def pause(self):
        with self.lock:
            if self.state != "recording": return False, "not recording"
            self.t_active += time.time() - self.t_resume; self.state = "paused"; return True, "paused"

    def resume(self):
        with self.lock:
            if self.state != "paused": return False, "not paused"
            self.t_resume = time.time(); self.state = "recording"; return True, "recording"

    def stop(self):
        with self.lock:
            if self.state == "idle": return False, "not recording"
            if self.state == "recording": self.t_active += time.time() - self.t_resume
            self.state = "idle"
        self.q.join()                              # let the writer finish what it already has
        with self.lock:
            try: self._decisions.close()
            except Exception: pass
            self._write_meta(done=True)
            return True, self.dir

    def mark(self, label):
        with self.lock:
            if self.state == "idle": return False, "not recording"
            if label not in LABELS: return False, "unknown label"
            m = {"t": round(time.time(), 3), "label": label, "frame": self.n_seen}
            self.marks.append(m)
            try: self._decisions.write(json.dumps({"mark": m}) + "\n"); self._decisions.flush()
            except Exception: pass
            return True, label

    # ---- called from the pipeline (must be cheap) ----
    def add(self, lf, rf, ts, decision):
        if self.state != "recording": return
        self.n_seen += 1
        try: self.q.put_nowait((self.n_seen, lf, rf, ts, decision))
        except queue.Full: self.n_dropped += 1

    # ---- internals ----
    def _free_gb(self):
        os.makedirs(ROOT, exist_ok=True)
        s = os.statvfs(ROOT); return s.f_bavail * s.f_frsize / 1e9

    def _write_meta(self, done):
        meta = {"name": self.name, "scenario": self.scenario, "started": self.t_start, "done": done,
                "active_s": round(self.t_active, 1), "frames_saved": self.n_saved, "frames_dropped": self.n_dropped,
                "marks": self.marks, "jpeg_quality": JPEG_Q, "error": self.error}
        try: meta.update(self.meta_fn())
        except Exception as e: meta["meta_error"] = str(e)
        with open(os.path.join(self.dir, "meta.json"), "w") as f: json.dump(meta, f, indent=1)

    def _writer(self):
        try: os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
        except Exception: pass
        while True:
            item = self.q.get()
            try:
                i, lf, rf, ts, dec = item
                d = self.dir
                a = cv2.imencode(".jpg", lf, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1]
                b = cv2.imencode(".jpg", rf, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1]
                a.tofile(os.path.join(d, "left", f"{i:06d}.jpg")); b.tofile(os.path.join(d, "right", f"{i:06d}.jpg"))
                dec = dict(dec, i=i, ts=round(ts, 3)); self._decisions.write(json.dumps(dec, default=_num) + "\n")
                self.n_saved += 1; self.bytes += a.nbytes + b.nbytes
                if self.n_saved % 25 == 0:
                    self._decisions.flush()
                    if self._free_gb() < MIN_FREE_GB:
                        self.error = "disk nearly full - recording stopped"; self.state = "idle"
            except Exception as e:
                self.error = f"writer error: {e}"; self.state = "idle"
            finally:
                self.q.task_done()

    def status(self):
        with self.lock:
            act = self.t_active + (time.time() - self.t_resume if self.state == "recording" else 0.0)
            return {"state": self.state, "name": self.name, "scenario": self.scenario, "dir": os.path.basename(self.dir) if self.dir else "",
                    "elapsed_s": round(act, 1), "saved": self.n_saved, "dropped": self.n_dropped, "queue": self.q.qsize(),
                    "mb": round(self.bytes / 1e6, 1), "free_gb": round(self._free_gb(), 1), "error": self.error,
                    "marks": self.marks[-8:], "n_marks": len(self.marks)}


def list_walks():
    out = []
    try:
        for d in sorted(os.listdir(ROOT), reverse=True)[:30]:
            p = os.path.join(ROOT, d)
            try: m = json.load(open(os.path.join(p, "meta.json")))
            except Exception: m = {}
            out.append({"dir": d, "scenario": m.get("scenario", "?"), "frames": m.get("frames_saved"), "dropped": m.get("frames_dropped"),
                        "active_s": m.get("active_s"), "marks": len(m.get("marks", [])), "done": m.get("done")})
    except FileNotFoundError: pass
    return out


def _walk_dir(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name or ""): return None
    d = os.path.join(ROOT, name)
    return d if os.path.isdir(d) else None


def delete_walk(name, rec, root=None):
    """remove one saved walk folder (never the one being recorded, never anything outside the walks folder)."""
    import shutil
    root = root or ROOT
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name or ""): return False, "no such walk"
    d = os.path.join(root, name)
    if not os.path.isdir(d) or os.path.islink(d): return False, "no such walk"
    if os.path.realpath(os.path.dirname(d)) != os.path.realpath(root): return False, "refused"
    if rec is not None and rec.state != "idle" and rec.dir and os.path.realpath(rec.dir) == os.path.realpath(d): return False, "this walk is being recorded - stop it first"
    try: shutil.rmtree(d)
    except Exception as e: return False, f"delete failed: {e}"
    return True, "deleted " + name


def walk_info(name):
    """compact per-frame data for the player: frame ids, seconds from start, what the vest said/did."""
    d = _walk_dir(name)
    if not d: return None
    ids, ts, head, snd = [], [], [], []
    try:
        for line in open(os.path.join(d, "decisions.jsonl")):
            try: j = json.loads(line)
            except Exception: continue
            if "mark" in j: continue
            ids.append(j["i"]); ts.append(j["ts"]); head.append(j.get("headline", ""))
            kinds = sorted({c["kind"] for c in j.get("audio", [])} | {c["kind"] for c in j.get("cues", []) if c["kind"] in ("steer", "stop")})
            snd.append({"k": kinds, "say": [x[1] for x in j.get("speech", [])], "z": j.get("zones", {}), "al": any(c.get("alarm") for c in j.get("audio", []))})
    except FileNotFoundError: return None
    t0 = ts[0] if ts else 0
    meta = {}
    try: meta = json.load(open(os.path.join(d, "meta.json")))
    except Exception: pass
    return {"dir": name, "scenario": meta.get("scenario"), "ids": ids, "t": [round(x - t0, 2) for x in ts], "head": head, "snd": snd}


def frame_path(name, i, cam):
    d = _walk_dir(name)
    if not d or cam not in ("left", "right"): return None
    p = os.path.join(d, cam, "%06d.jpg" % int(i))
    return p if os.path.exists(p) else None


PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Walk recorder</title><style>
:root{--bg:#0f1720;--card:#18232f;--line:#2a3948;--fg:#e8eef4;--mut:#8fa3b5;--ok:#3fb950;--bad:#f85149;--warn:#d29922}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px system-ui,sans-serif;padding:12px;max-width:640px;margin:auto}
h1{font-size:18px;margin:4px 0 10px}a{color:#58a6ff}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:12px}
button,select,input{font:inherit;border-radius:8px;border:1px solid var(--line);background:#223142;color:var(--fg);padding:12px 14px}
button{cursor:pointer}button:disabled{opacity:.35}.row{display:flex;gap:8px;flex-wrap:wrap}.row>*{flex:1}
#bStart{background:#1f6f3a}#bPause{background:#7a5a10}#bStop{background:#8b2b27}
#state{font-size:28px;font-weight:700}.rec{color:var(--bad)}.pau{color:var(--warn)}.mut{color:var(--mut);font-size:14px}
.mk{padding:14px 8px;font-size:15px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line)}
#err{color:var(--bad);font-weight:700}</style></head><body>
<h1>Walk recorder &middot; <a href="/">dashboard</a></h1>
<div class=card style="padding:6px"><div class=row style="gap:6px"><div><img id=vL src="/stream/left" style="width:100%;border-radius:6px;display:block"><div class=mut>camera (left)</div></div>
<div><img id=vO src="/stream/overlay" style="width:100%;border-radius:6px;display:block"><div class=mut>what the vest sees (red = obstacle in range)</div></div></div></div>
<div class=card id=player style="display:none;padding:8px"><div class=row style="align-items:center"><b id=pname style="flex:3;font-size:14px"></b><button id=pClose style="flex:0">Back to live</button></div>
<div style="position:relative"><img id=pimg style="width:100%;border-radius:6px;display:block"><div id=pbadge style="position:absolute;left:8px;top:8px;padding:4px 10px;border-radius:6px;font-weight:700;background:#000a"></div></div>
<input type=range id=pseek min=0 max=0 value=0 style="width:100%;margin:8px 0"><div class=row style="align-items:center"><button id=pPlay style="flex:0 0 110px">Play</button>
<select id=pspd style="flex:0 0 90px"><option value=0.5>0.5x</option><option value=1 selected>1x</option><option value=2>2x</option><option value=4>4x</option></select><span id=pinfo class=mut style="flex:3"></span></div></div>
<div class=card><div id=state>idle</div><div id=info class=mut>-</div><div id=err></div></div>
<div class=card><div class=row><input id=name placeholder="name e.g. corridor_1" value="walk"><select id=scen></select></div>
<div class=row style="margin-top:8px"><button id=bStart>Start</button><button id=bPause disabled>Pause</button><button id=bStop disabled>Stop</button></div>
<div class=mut style="margin-top:8px">Audio keeps working while recording. Pause = stop saving, keep the same folder. Just pick the type: the walk is annotated afterwards from the video.</div></div>
<div class=card><div class=mut>Saved walks</div><table id=walks></table></div>
<script>
const $=id=>document.getElementById(id);
const LABELS={obstacle_ahead:"Obstacle ahead",obstacle_left:"Obstacle left",obstacle_right:"Obstacle right",passing_beside:"Passing beside",clear_walk:"Clear path",note:"Note"};
$('scen').innerHTML=__SCENARIOS__.map(s=>`<option>${s}</option>`).join('');
async function call(p){try{const r=await fetch('/rec/'+p);const t=await r.text();if(!r.ok)alert(t);}catch(e){alert('request failed')}tick()}
$('bStart').onclick=()=>call('start?name='+encodeURIComponent($('name').value)+'&scenario='+$('scen').value);
$('bPause').onclick=()=>call($('bPause').dataset.a);
$('bStop').onclick=()=>{if(confirm('Stop and save this recording?'))call('stop')};
let W=null,pi=0,timer=null,pimg=$('pimg');
function showFrame(k){pi=k;const n=W.ids[k];pimg.src=`/rec/frame?dir=${W.dir}&i=${n}&cam=left`;$('pseek').value=k;const sn=W.snd[k],h=W.head[k]||'';
 const bad=sn.k.length>0;$('pbadge').textContent=h||'-';$('pbadge').style.color=sn.al?'#f85149':bad?'#d29922':'#3fb950';
 $('pinfo').textContent=`frame ${n} \u00b7 ${W.t[k].toFixed(1)} / ${W.t[W.t.length-1].toFixed(1)} s \u00b7 sounds: ${bad?sn.k.join('+'):'none'}${sn.say.length?' \u00b7 says: '+sn.say.join('; '):''}${sn.z&&sn.z.ahead!=null?' \u00b7 ahead '+sn.z.ahead+' m':''}`}
function stepPlay(){if(!W)return;if(pi>=W.ids.length-1){stopPlay();return}const sp=+$('pspd').value;const dt=(W.t[pi+1]-W.t[pi])*1000/sp;
 timer=setTimeout(()=>{showFrame(pi+1);stepPlay()},Math.max(20,Math.min(dt,1500)))}
function stopPlay(){clearTimeout(timer);timer=null;$('pPlay').textContent='Play'}
$('pPlay').onclick=()=>{if(timer){stopPlay();return}if(pi>=W.ids.length-1)showFrame(0);$('pPlay').textContent='Pause';stepPlay()};
$('pseek').oninput=e=>{stopPlay();showFrame(+e.target.value)};
$('pClose').onclick=()=>{stopPlay();W=null;$('player').style.display='none'};
async function openWalk(d){try{const r=await fetch('/rec/walk?dir='+encodeURIComponent(d));if(!r.ok){alert('cannot open this walk');return}W=await r.json();
 if(!W.ids.length){alert('this walk has no frames');W=null;return}
 $('player').style.display='block';$('pname').textContent=W.dir+' ('+W.scenario+')';$('pseek').max=W.ids.length-1;showFrame(0);$('player').scrollIntoView({behavior:'smooth'})}catch(e){alert('failed to load')}}
async function delWalk(d){if(!confirm('Delete this recording permanently?\n'+d+'\nThis cannot be undone.'))return;
 if(W&&W.dir===d){stopPlay();W=null;$('player').style.display='none'}
 const r=await fetch('/rec/delete?dir='+encodeURIComponent(d)+'&confirm=yes');if(!r.ok)alert(await r.text());tick()}
function mmss(s){s=Math.round(s);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')}
async function tick(){try{
 const s=await (await fetch('/rec/status')).json();
 const st=$('state');st.textContent=s.state==='recording'?'● RECORDING '+mmss(s.elapsed_s):s.state==='paused'?'⏸ PAUSED '+mmss(s.elapsed_s):'idle';
 st.className=s.state==='recording'?'rec':s.state==='paused'?'pau':'';
 $('info').textContent=s.state==='idle'?`free disk ${s.free_gb} GB`:`${s.dir} · ${s.saved} frames (${s.mb} MB) · dropped ${s.dropped} · queue ${s.queue} · marks ${s.n_marks} · free ${s.free_gb} GB`;
 $('err').textContent=s.error||'';
 $('bStart').disabled=s.state!=='idle';$('bPause').disabled=s.state==='idle';$('bStop').disabled=s.state==='idle';
 $('bPause').textContent=s.state==='paused'?'Resume':'Pause';$('bPause').dataset.a=s.state==='paused'?'resume':'pause';
 $('name').disabled=$('scen').disabled=s.state!=='idle';
 const w=await (await fetch('/rec/list')).json();
 $('walks').innerHTML='<tr><th></th><th>folder</th><th>type</th><th>frames</th><th>s</th></tr>'+w.map(x=>`<tr><td>${x.frames?`<button style="padding:4px 10px" onclick="openWalk('${x.dir}')">Play</button>`:''} <button style="padding:4px 10px;background:#8b2b27" onclick="delWalk('${x.dir}')">Delete</button></td><td>${x.dir}</td><td>${x.scenario}</td><td>${x.frames??'-'}${x.dropped?' (drop '+x.dropped+')':''}</td><td>${x.active_s??'-'}</td></tr>`).join('');
}catch(e){$('info').textContent='no connection to the vest'}}
function reviv(id,u){const i=$(id);i.onerror=()=>setTimeout(()=>{i.src=u+'?'+Date.now()},1500)}
reviv('vL','/stream/left');reviv('vO','/stream/overlay');
tick();setInterval(tick,1000);
</script></body></html>"""
PAGE = PAGE.replace("__SCENARIOS__", json.dumps(list(SCENARIOS)))      # one list, so the dropdown can never offer a type the server would silently turn into "mixed"
