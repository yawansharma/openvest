"""Evaluation dashboard (single self-contained page, no external libraries - works offline on the LAN)."""
PAGE = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Navigation vest - live evaluation</title>
<style>
:root{--bg:#0e1116;--card:#171b22;--line:#2a313c;--tx:#e6e9ee;--dim:#8b95a5;--ok:#35c36a;--warn:#f0b429;--bad:#ef4444;--info:#4da3ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:13px/1.35 system-ui,Segoe UI,Roboto,sans-serif}
header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 12px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:5}
h1{font-size:15px;margin:0 12px 0 0}.chip{padding:2px 9px;border-radius:99px;background:var(--card);border:1px solid var(--line);white-space:nowrap}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.dim{color:var(--dim)}
button{background:var(--card);color:var(--tx);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}button:hover{border-color:var(--info)}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:10px;padding:10px}
@media(max-width:1000px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}.card h2{font-size:12px;margin:0 0 6px;color:var(--dim);font-weight:600;letter-spacing:.04em;text-transform:uppercase}
.videos{display:grid;grid-template-columns:1fr 1fr;gap:6px}.videos figure{margin:0}.videos img{width:100%;display:block;background:#000;border-radius:4px;aspect-ratio:656/492}
figcaption{font-size:11px;color:var(--dim);margin-top:2px}
#headline{font-size:26px;font-weight:700;padding:8px 10px;border-radius:6px;margin-bottom:6px}
.h-clear{background:#12301f;color:var(--ok)}.h-caution{background:#3a2d0b;color:var(--warn)}.h-stop{background:#3b1414;color:var(--bad)}.h-lost{background:#3b1414;color:var(--bad)}
table{border-collapse:collapse;width:100%}td,th{padding:2px 6px;text-align:left;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th{color:var(--dim);font-weight:600}
canvas{width:100%;display:block;background:#0b0e13;border-radius:6px}
.bar{position:relative;height:18px;background:#0b0e13;border-radius:4px;margin:3px 0 7px}.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.bar b{position:absolute;top:0;bottom:0;width:2px}.bar span{position:absolute;left:6px;top:0;line-height:18px;font-size:11px}
#log{height:300px;overflow:auto;font-family:ui-monospace,Menlo,monospace;font-size:12px}#log div{padding:1px 4px;border-bottom:1px solid #1e242d}
.k-cue{color:#c084fc}.k-speak{color:var(--info)}.k-system{color:var(--bad)}.k-info{color:var(--dim)}.k-muted{color:var(--dim);text-decoration:line-through}
.p0{border-left:3px solid var(--bad)}.p1{border-left:3px solid var(--warn)}.p2{border-left:3px solid #c084fc}.p3{border-left:3px solid var(--info)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px}.mono{font-family:ui-monospace,Menlo,monospace}
</style></head><body>
<header><h1>Navigation vest &middot; live evaluation</h1>
<span class=chip id=cVision>vision</span><span class=chip id=cNpu>npu</span><span class=chip id=cFps>fps</span><span class=chip id=cLat>latency</span>
<span class=chip id=cTemp>temp</span><span class=chip id=cValid>depth valid</span><span class=chip id=cMount>mount</span>
<span style="flex:1"></span><button id=bSpeech>Speech: system only</button><button id=bMute>Mute audio</button><button id=bDepth>Depth: raw stereo</button><button id=bFix>Shift fix: off</button><button id=bSm>Smoothing: off</button><button id=bRaft>RAFT on Hailo: off</button><button id=bDp2>Depth Pro 2 on Hailo: off</button><button id=bExp>Exposure cap: off</button><button id=bLevel>Level camera</button><a href="/record" style="color:#58a6ff;margin-left:8px">Recorder</a><a href="/review" style="color:#58a6ff;margin-left:8px">Review</a></header>
<main>
<section>
 <div class=card><h2>Obstacle region &mdash; the ONLY area that can create an obstacle</h2>
  <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:center">
   <button id=bShape>Shape: corridor (railway lines)</button>
   <label id=lWidth>half-width <b id=vWidth>0.60</b> m <input type=range id=sWidth min=0.2 max=1.5 step=0.05 value=0.6></label>
   <label id=lHalf style="display:none">half-angle <b id=vHalf>20</b>&deg; <input type=range id=sHalf min=5 max=45 step=1 value=20></label>
   <label>range <b id=vRange>2.0</b> m <input type=range id=sRange min=0.6 max=4 step=0.1 value=2></label>
   <button id=bLines>Region lines on images: off</button>
   <span class=dim style="font-size:11px"><span style="color:#ffff00">&#9473;</span> yellow rails on the floor = side limits (bright = counts, dim = beyond range) &middot; <span style="color:#ffd700">&#9473;</span> gold cross-line = range limit &middot; grey rails = flank, only used to pick the free side, never beeps &middot; outside the rails or beyond the gold line = NOT an obstacle</span></div></div>
 <div class=card style="margin-top:10px"><h2>What the vest sees (updates live)</h2><div class=videos>
  <figure><img data-snap="overlay"><figcaption>DECISION OVERLAY &middot; <span style="color:#ff5252">red = counted as obstacle</span> (inside the wedge, within range) &middot; <span style="color:#78a8d8">blue-grey = solid but IGNORED</span> (outside the region or too far) &middot; green boxes = NPU detections</figcaption></figure>
  <figure><img data-snap="depth"><figcaption>DEPTH MAP (what the vest uses: raw stereo, or FUSION when selected) &middot; near = warm, far = cool, dark = no depth</figcaption></figure>
  <figure><img data-snap="raw"><figcaption>RAW STEREO &middot; before fusion (only while Depth = FUSION)</figcaption></figure>
  <figure><img data-snap="neural"><figcaption>NEURAL depth &middot; relative, no metric scale; warm = near (only while Depth = FUSION)</figcaption></figure>
  <figure><img data-snap="left"><figcaption>LEFT camera (rectified)</figcaption></figure>
  <figure><img data-snap="right"><figcaption>RIGHT camera (rectified)</figcaption></figure></div></div>
 <div class=card style="margin-top:10px"><h2>Decision &amp; command log &mdash; cues started/ended, words spoken, system alerts (newest first)</h2><div id=log></div></div>
</section>
<section>
 <div class=card id=stairscard style="margin-bottom:10px"><div id=stairs style="font-size:22px;font-weight:700;padding:8px 10px;border-radius:6px;background:#1b2433">STAIRS: &ndash;</div>
  <div style="height:10px;background:#1b2433;border-radius:5px;margin-top:6px;overflow:hidden"><i id=stairsbar style="display:block;height:100%;width:0;background:#35c36a"></i></div>
  <div id=stairsdim class=dim style="font-size:11px;margin-top:4px">staircase probability (no neural net: edges + depth features) &middot; spoken when a staircase appears</div></div>
 <div class=card><div id=headline class=h-clear>CLEAR</div><div id=nowsaying class=dim>last spoken: &ndash;</div></div>
 <div class=card style="margin-top:10px"><h2>Sounds playing now (guide ch.9 arbiter: max 3 cues, ranked by consequence)</h2><table id=cues></table>
  <div class=dim style="font-size:11px">ONE beep at a time: left earbud only = obstacle on the left, right earbud only = obstacle on the right, both earbuds = obstacle straight ahead; silent unless something is inside the obstacle wedge &middot; faster = closer &middot; spoken: "Move slightly left/right", then 'Approaching obstacle in N metres, move left' &middot; stop = low warble + 'Stop' &middot; system = low triple pulse</div>
  <div style="margin-top:6px" class=dim>audition (wear the earbuds): <span id=tests></span></div></div>
 <div class=card style="margin-top:10px"><h2>Zones &mdash; nearest obstacle (smoothed over 3 frames)</h2><div id=zones></div>
  <div class=dim style="font-size:11px">white tick = range limit of the wedge &middot; AHEAD = inside the wedge (shown even when beyond the limit, so you can see what is ignored) &middot; LEFT/RIGHT = flank context only, never alarms &middot; raw (unsmoothed) value in brackets</div></div>
 <div class=card style="margin-top:10px"><h2>Top-down view (camera at bottom, 5 m range)</h2><canvas id=radar width=520 height=330></canvas></div>
 <div class="card" style="margin-top:10px"><h2>Detected objects (NPU + depth)</h2><table id=objs></table>
  <h2 style="margin-top:8px">Floor hazards</h2><div id=floor class=mono></div></div>
 <div class="card" style="margin-top:10px"><h2>Pipeline time per frame</h2><canvas id=tbar width=520 height=60></canvas><div id=ttxt class="mono dim" style="font-size:11px"></div>
  <canvas id=spark width=520 height=150 style="margin-top:6px"></canvas><div class=dim style="font-size:11px">fps (blue) &middot; frame age at decision, ms/10 (orange) &middot; nearest ahead obstacle, m (red)</div></div>
 <div class="card" style="margin-top:10px"><h2>Thresholds in force</h2><div id=thr class="mono dim" style="font-size:11px"></div></div>
</section></main>
<script>
const $=id=>document.getElementById(id);let lastEv=-1,hist=[],muted=false;
const col={0:'#ef4444',1:'#f0b429',2:'#c084fc',3:'#4da3ff'};
function chip(el,txt,cls){el.textContent=txt;el.className='chip '+cls}
function fmt(v,d=2){return v==null?'-':(+v).toFixed(d)}
async function tick(){let s;try{s=await (await fetch('/status',{cache:'no-store'})).json()}catch(e){chip($('cVision'),'no connection','bad');return}
 chip($('cVision'),'vision: '+s.vision,s.vision=='ok'?'ok':'bad');chip($('cNpu'),'NPU '+(s.npu?'on':'OFF'),s.npu?'ok':'bad');
 chip($('cFps'),s.fps+' fps',s.fps>=6?'ok':'warn');chip($('cLat'),'frame age '+fmt(s.latency_ms,0)+' ms',s.latency_ms<150?'ok':'warn');
 chip($('cTemp'),s.temp_c+' C',s.temp_c<75?'ok':'bad');chip($('cValid'),'depth valid '+Math.round(s.valid_frac*100)+'%',s.valid_frac>0.1?'ok':'warn');
 chip($('cMount'),s.mount?('levelled: tilt '+s.mount.pitch_deg+'° h '+s.mount.height_m+' m'):'NOT levelled (floor alerts off)',s.mount?'ok':'warn');
 muted=s.mute;window.verb=s.verbosity;window.dm=s.depth_mode;window.sfix=s.stereo_fix;window.ssm=s.smoothing;$('bRaft').textContent='RAFT on Hailo: '+(s.raft?'ON ('+s.fps+' fps, '+s.raft_ms+' ms per frame)':s.raft_available?'off':'unavailable')+(s.raft_error?' ERROR: '+s.raft_error:'');$('bRaft').style.background=s.raft?'#1f6feb':'';$('bDp2').textContent='Depth Pro 2 on Hailo: '+(s.dp2?'ON ('+s.fps+' fps, '+s.dp2_ms+' ms per frame, '+s.dp2_model+')':s.dp2_available?'off':'unavailable')+(s.dp2_error?' ERROR: '+s.dp2_error:'');$('bDp2').style.background=s.dp2?'#1f6feb':'';window.sdp2=s.dp2;$('bExp').textContent='Exposure cap: '+(s.expo_cap?'ON, '+s.expo_cap_ms+' ms':s.expo_avail?'off':'unavailable')+(s.exp_ms!=null?' (now '+s.exp_ms+' ms, gain '+s.gain+')':'');$('bExp').style.background=s.expo_cap?'#1f6feb':'';window.sexp=s.expo_cap;window.sraft=s.raft;$('bFix').textContent='Shift fix: '+(s.stereo_fix?'ON (shift '+s.shift_px+' px, '+Math.round(100*s.neg_frac)+'% behind infinity)':'off');$('bSm').textContent='Smoothing: '+(s.smoothing?'ON':'off');$('bFix').style.background=s.stereo_fix?'#1f6feb':'';$('bSm').style.background=s.smoothing?'#1f6feb':'';if(s.fix_error)$('bFix').textContent+=' ERROR: '+s.fix_error;$('bDepth').textContent=s.depth_mode=='fusion'?('Depth: FUSION (stereo + NPU'+(s.fusion?', fit '+s.fusion.inlier:', fit failed - raw this frame')+')'):'Depth: raw stereo'+(s.fusion_error?' (fusion failed: '+s.fusion_error+')':s.fusion_available?'':' (fusion unavailable)');$('bDepth').style.borderColor=s.fusion_error?'#f85149':'';$('bMute').textContent=muted?'Unmute audio':'Mute audio';$('bSpeech').textContent=s.verbosity?'Speech: sparse hazard words + sounds':'Speech: system only (sounds for hazards)';
 const h=$('headline');h.textContent=s.headline.text;h.className={clear:'h-clear',caution:'h-caution',stop:'h-stop',lost:'h-lost'}[s.headline.level];
 const st=s.stairs||{enabled:false,reason:'no data'},sb=$('stairs'),sbar=$('stairsbar');
 if(!st.enabled){sb.textContent='STAIRS: off ('+(st.reason||'')+')';sb.style.background='#1b2433';sb.style.color='#8b95a5';sbar.style.width='0'}
 else{const dir=st.on?(st.dir=='up'?'UP':st.dir=='down'?'DOWN':'?'):'';sb.textContent=st.on?('STAIRS '+dir+' AHEAD  ('+Math.round(st.p*100)+'%)'):('no staircase  ('+Math.round(st.p*100)+'%)');
  sb.style.background=st.on?(st.dir=='down'?'#7a2d2d':'#7a5a1d'):'#1b2433';sb.style.color=st.on?'#fff':'#8b95a5';sbar.style.width=Math.round(st.p*100)+'%';sbar.style.background=st.on?'#f59e0b':'#35c36a';
  $('stairsdim').textContent='probability of a staircase '+st.p+' (raw '+st.p_raw+') · if staircase: P(up) '+st.p_up+' · '+st.ms+' ms per frame';}
 // zones
 let zh='';for(const z of ['left','ahead','right']){const v=s.zones[z],r=s.zones_raw[z],lim=z=='ahead'?s.thr.wedge_range_m:null,warn=null;
  const w=v==null?0:Math.max(2,100*(1-Math.min(v,5)/5)),c=v==null?'#35c36a':(z!='ahead'?'#5b6b8a':(v<lim?'#ef4444':'#8b95a5'));
  zh+=`<div>${z.toUpperCase()}</div><div class=bar><i style="width:${w}%;background:${c}55"></i>${lim?`<b style="left:${100*(1-lim/5)}%;background:#fff"></b>`:''}<span>${v==null?'clear':fmt(v)+' m'}${z=='ahead'&&v!=null?(v<lim?' <b class=bad>OBSTACLE</b>':' <span class=dim>beyond range: ignored</span>'):(z!='ahead'?' <span class=dim>context</span>':'')} <span class=dim>(raw ${r==null?'-':fmt(r)})</span></span></div>`}
 $('zones').innerHTML=zh;
 // active cues
 let ct='<tr><th>sound</th><th>direction</th><th>dist</th><th>urgency</th><th>tone</th><th>repeat</th><th>level</th></tr>';
 for(const c of s.cues){const dir=c.az<-14?'left '+Math.round(-c.az)+'\u00b0':c.az>14?'right '+Math.round(c.az)+'\u00b0':'ahead';
  ct+=`<tr><td><b>${c.kind}</b></td><td>${dir}</td><td>${fmt(c.dist,1)} m</td><td><div class=bar style="margin:0;height:10px;width:80px"><i style="width:${100*c.urg}%;background:${c.alarm?'#ef4444':'#f0b429'}"></i></div></td><td>${c.tone} ${c.freq} Hz</td><td>every ${fmt(c.period_s,2)} s</td><td class=${c.alarm?'bad':'warn'}>${c.alarm?'ALARM':'warn'}</td></tr>`}
 $('cues').innerHTML=ct+(s.cues.length?'':'<tr><td colspan=7 class=ok>silence (path clear)</td></tr>');
 // objects
 let t='<tr><th>object</th><th>conf</th><th>dist</th><th>bearing</th><th>where</th></tr>';
 for(const o of s.objects){const w=o.bearing<-14?'left':o.bearing>14?'right':'ahead';t+=`<tr><td>${o.label}</td><td>${fmt(o.score,2)}</td><td>${o.dist==null?'<span class=dim>no depth</span>':fmt(o.dist,1)+' m'}</td><td>${fmt(o.bearing,0)}°</td><td>${w}</td></tr>`}
 $('objs').innerHTML=t+(s.objects.length?'':'<tr><td colspan=5 class=dim>none</td></tr>');
 $('floor').innerHTML=typeof s.floor=='string'?'<span class=warn>'+s.floor+'</span>':
  `drop: ${s.floor.drop?('<span class=bad>'+fmt(s.floor.drop[0],1)+' m, '+fmt(s.floor.drop[1],2)+' m deep</span>'):'none'}<br>step up: ${s.floor.step_up?('<span class=warn>'+fmt(s.floor.step_up[0],1)+' m, '+fmt(s.floor.step_up[1],2)+' m high</span>'):'none'}<br>stairs: ${s.floor.stairs?'<span class=warn>yes</span>':'no'}`;
 // log
 for(const e of s.events){if(e.id<=lastEv)continue;lastEv=e.id;const d=document.createElement('div');d.className='p'+(e.pri??3);
  d.innerHTML=`<span class=dim>${e.t}</span> <span class="k-${e.kind}">[${e.kind}${e.pri!=null?' p'+e.pri:''}]</span> ${e.text} <span class=dim>${e.ctx||''}</span>`;
  const L=$('log');L.insertBefore(d,L.firstChild);while(L.childNodes.length>300)L.removeChild(L.lastChild);
  if(e.kind=='speak'||e.kind=='system')$('nowsaying').innerHTML='last spoken: <b>'+e.text+'</b> <span class=dim>('+e.t+')</span>'}
 // timing
 const tm=s.timing_ms,order=[['capture_wait','#64748b'],['depth','#f97316'],['zones','#eab308'],['floor','#84cc16'],['policy','#22c55e'],['render','#a855f7']];
 const c=$('tbar').getContext('2d');c.clearRect(0,0,520,60);let x=0,tot=order.reduce((a,[k])=>a+(tm[k]||0),0),sc=500/Math.max(tot,150);
 c.font='10px sans-serif';order.forEach(([k,cl],i)=>{const w=(tm[k]||0)*sc;c.fillStyle=cl;c.fillRect(10+x,8,w,22);c.fillStyle='#ddd';c.fillText(k+' '+fmt(tm[k],0),10+x,45+(i%2)*11);x+=w});
 $('ttxt').textContent=`loop ${fmt(tot,0)} ms | NPU (parallel thread) ${fmt(tm.npu,0)} ms | frame age at decision ${fmt(s.latency_ms,0)} ms (target < 150) | drawing these videos (own thread) ${fmt(tm.draw_thread,0)} ms`;
 $('thr').textContent=Object.entries(s.thr).map(([k,v])=>k+'='+v).join('  ');
 $('lWidth').style.display=s.thr.shape=='corridor'?'':'none';$('lHalf').style.display=s.thr.shape=='corridor'?'none':'';$('bShape').textContent=s.thr.shape=='corridor'?'Shape: corridor (railway lines)':'Shape: wedge (radial angle)';
 if(document.activeElement!==$('sWidth')){$('sWidth').value=s.thr.half_width_m;$('vWidth').textContent=fmt(s.thr.half_width_m,2)}
 if(document.activeElement!==$('sHalf')){$('sHalf').value=s.thr.wedge_half_deg;$('vHalf').textContent=s.thr.wedge_half_deg}
 if(document.activeElement!==$('sRange')){$('sRange').value=s.thr.wedge_range_m;$('vRange').textContent=fmt(s.thr.wedge_range_m,1)}
 hist.push([s.fps,s.latency_ms/10,s.zones_raw.ahead==null?NaN:s.zones_raw.ahead]);if(hist.length>150)hist.shift();draw(s);
}
function draw(s){
 const c=$('radar').getContext('2d'),W=520,H=330,ox=W/2,oy=H-14,m=(H-30)/5;c.clearRect(0,0,W,H);
 const P=(x,y)=>[ox+x*m,oy-y*m];c.strokeStyle='#223';c.fillStyle='#667';c.font='10px sans-serif';
 for(let r=1;r<=5;r++){c.beginPath();c.arc(ox,oy,r*m,Math.PI*1.18,Math.PI*1.82);c.stroke();c.fillText(r+' m',ox+4,oy-r*m+10)}
 const hd=s.thr.wedge_half_deg,R=s.thr.wedge_range_m,fd=hd+s.thr.flank_deg,FR=s.thr.flank_range_m,rad=a=>a*Math.PI/180;
 const wedge=(deg,rng,fill)=>{c.fillStyle=fill;c.beginPath();c.moveTo(ox,oy);for(let a=-deg;a<=deg;a+=2){const p=P(rng*Math.sin(rad(a)),rng*Math.cos(rad(a)));c.lineTo(p[0],p[1])}c.closePath();c.fill()};
 const corr=s.thr.shape=='corridor',CW=s.thr.half_width_m,CFW=CW+s.thr.flank_width_m;
 if(corr){c.fillStyle='#2a2f4a55';let a=P(-CFW,0),b=P(CFW,FR);c.fillRect(a[0],b[1],b[0]-a[0],a[1]-b[1]);c.fillStyle='#1b3a2a99';a=P(-CW,0);b=P(CW,R);c.fillRect(a[0],b[1],b[0]-a[0],a[1]-b[1])}
 else{wedge(fd,FR,'#2a2f4a55');wedge(hd,Math.max(R,0.1),'#1b3a2a99')}
 c.lineWidth=2;c.strokeStyle='#ffff00';if(corr){for(const x of [-CW,CW]){const p=P(x,0),q=P(x,R);c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(q[0],q[1]);c.stroke()}
  c.strokeStyle='#ffd700';let a=P(-CW,R),b=P(CW,R);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke();c.lineWidth=1;c.fillStyle='#ffd700';c.fillText('+/-'+fmt(CW,2)+' m wide, <= '+fmt(R,1)+' m = obstacle',ox+CW*m+6,oy-R*m-4)}
 else for(const a of [-hd,hd]){const p=P(R*Math.sin(rad(a)),R*Math.cos(rad(a)));c.beginPath();c.moveTo(ox,oy);c.lineTo(p[0],p[1]);c.stroke();
  const q=P(5*Math.sin(rad(a)),5*Math.cos(rad(a)));c.save();c.setLineDash([3,5]);c.strokeStyle='#ffff0055';c.lineWidth=1;c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(q[0],q[1]);c.stroke();c.restore()}
 if(!corr){c.strokeStyle='#ffd700';c.beginPath();for(let a=-hd;a<=hd;a+=2){const p=P(R*Math.sin(rad(a)),R*Math.cos(rad(a)));a==-hd?c.moveTo(p[0],p[1]):c.lineTo(p[0],p[1])}c.stroke();c.lineWidth=1;
  c.fillStyle='#ffd700';c.fillText('+/-'+hd+'\u00b0  <= '+fmt(R,1)+' m = obstacle',ox+6,oy-R*m-4)}
 const zp={left:-(hd+s.thr.flank_deg/2),ahead:0,right:hd+s.thr.flank_deg/2},zx={left:-(CW+CFW)/2,ahead:0,right:(CW+CFW)/2};
 for(const z of ['left','ahead','right']){const v=s.zones[z];if(v==null)continue;
  c.fillStyle=z=='ahead'?(v<R?'#ef4444':'#8b95a5'):'#5b6b8a';const p=corr?P(zx[z],v):P(v*Math.sin(rad(zp[z])),v*Math.cos(rad(zp[z])));c.fillRect(p[0]-8,p[1]-2,16,4)}
 for(const o of s.objects){if(o.dist==null)continue;const th=o.bearing*Math.PI/180,p=P(o.dist*Math.sin(th),o.dist*Math.cos(th));
  c.fillStyle='#4da3ff';c.beginPath();c.arc(p[0],p[1],5,0,7);c.fill();c.fillStyle='#cde';c.fillText(o.label+' '+fmt(o.dist,1),p[0]+7,p[1]+3)}
 if(typeof s.floor!='string'){if(s.floor.drop){const p=P(0,s.floor.drop[0]);c.fillStyle='#ef4444';c.fillText('▼ DROP',p[0]+8,p[1])}
  if(s.floor.step_up){const p=P(0,s.floor.step_up[0]);c.fillStyle='#f0b429';c.fillText('▲ STEP',p[0]+8,p[1])}}
 c.fillStyle='#fff';c.beginPath();c.moveTo(ox,oy-7);c.lineTo(ox-6,oy+5);c.lineTo(ox+6,oy+5);c.fill();
 const sp=$('spark').getContext('2d'),w=520,hh=150;sp.clearRect(0,0,w,hh);
 [[0,'#4da3ff',15],[1,'#f0b429',20],[2,'#ef4444',5]].forEach(([i,cl,mx])=>{sp.strokeStyle=cl;sp.beginPath();let pen=false;hist.forEach((r,k)=>{const v=r[i];if(isNaN(v)){pen=false;return}
  const X=k*w/150,Y=hh-6-(Math.min(v,mx)/mx)*(hh-12);if(!pen){sp.moveTo(X,Y);pen=true}else sp.lineTo(X,Y)});sp.stroke()});
}
document.querySelectorAll('img[data-snap]').forEach(im=>{let busy=false;const tick=()=>{if(busy)return;busy=true;im.onload=im.onerror=()=>{busy=false};im.src='/snap/'+im.dataset.snap+'?t='+Date.now()};setInterval(tick,330);tick()});   /* single-frame polling: MJPEG streams hold a connection each and browsers allow only 6 per host, which froze the buttons */
$('bExp').onclick=()=>fetch('/expocap?level='+((window.sexp+1)%3)).then(r=>{if(!r.ok)alert('Exposure cap not available')});$('bRaft').onclick=()=>fetch('/raft?on='+(window.sraft?0:1)).then(r=>{if(!r.ok)alert('RAFT on Hailo not available')});$('bDp2').onclick=()=>fetch('/dp2?on='+(window.sdp2?0:1)).then(r=>{if(!r.ok)alert('Depth Pro 2 on Hailo not available')});$('bFix').onclick=()=>fetch('/stereofix?on='+(window.sfix?0:1));$('bSm').onclick=()=>fetch('/smooth?on='+(window.ssm?0:1)).then(r=>{if(!r.ok)alert('Smoothing not available')});
$('bDepth').onclick=()=>fetch('/depthmode?m='+(window.dm=='fusion'?'raw':'fusion')).then(r=>r.text().then(t=>{if(!r.ok)alert('Fusion not available: '+t)}));
$('bSpeech').onclick=()=>fetch('/verbosity?v='+(window.verb?0:1));
const T=[['obstacle',0.4],['obstacle',0.9,1],['stop',0.6],['system',1]];let th='';
for(const [k,u,a] of T)for(const az of [-60,0,60])th+=`<button onclick="fetch('/test?kind=${k}&az=${az}&urg=${u}&alarm=${a||0}')">${k}${a?' ALARM':''} ${az<0?'L':az>0?'R':'C'}</button> `;
$('tests').innerHTML=th;
let wshape='corridor';$('bShape').onclick=()=>{wshape=wshape=='corridor'?'wedge':'corridor';fetch('/wedge?shape='+wshape)};
$('sWidth').oninput=e=>{$('vWidth').textContent=(+e.target.value).toFixed(2);fetch('/wedge?width='+e.target.value)};
let showLines=false;$('bLines').onclick=()=>{showLines=!showLines;$('bLines').textContent='Region lines on images: '+(showLines?'on':'off');fetch('/wedge?show='+(showLines?1:0))};
$('sHalf').oninput=e=>{$('vHalf').textContent=e.target.value;fetch('/wedge?half='+e.target.value)};
$('sRange').oninput=e=>{$('vRange').textContent=(+e.target.value).toFixed(1);fetch('/wedge?range='+e.target.value)};
$('bMute').onclick=()=>fetch('/mute?on='+(muted?0:1));$('bLevel').onclick=()=>{fetch('/level');alert('Levelling requested: stand on a flat clear floor and hold still. The result is spoken and logged.')};
setInterval(tick,250);tick();
</script></body></html>"""
