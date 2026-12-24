"""Picture figures (depth maps) and small .dat tables for the charts.  Everything is read from saved chip outputs; nothing is typed in."""
import numpy as np, cv2, json
D="/home/admin/navigation/models/depthpro2/eval/"; F=537/656; W,H,G=256,192,6
def col(inv):
    d=np.clip(F/np.maximum(inv.astype(np.float32),1e-3),.5,20); v=1-(np.log(d)-np.log(.5))/(np.log(20)-np.log(.5)); return cv2.applyColorMap((v*255).astype(np.uint8),cv2.COLORMAP_INFERNO)
def grid(rows,name):
    c=[]
    for r in rows: c+= [np.hstack([x for a in r for x in (cv2.resize(a,(W,H)),np.full((H,G,3),255,np.uint8))][:-1]),]
    g=[x for r in c for x in (r,np.full((G,r.shape[1],3),255,np.uint8))][:-1]; cv2.imwrite("fig/"+name,np.vstack(g),[1,93])
im=np.load(D+"big/big.npz")["images"]; ref=np.load(D+"big/big.npz.ref.npy"); P={n:np.load(D+f"big/big_{n}.npy") for n in ("p9","rf1")}
ids=[0,135,170,241,251,291]; bgr=lambda a: cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
grid([[bgr(im[i]) for i in ids],[col(ref[i]) for i in ids],[col(P["p9"][i]) for i in ids],[col(P["rf1"][i]) for i in ids]],"examples.jpg")
e=lambda r,q:(100*np.median(np.abs(q[r>.08].astype(np.float32)/r[r>.08]-1)))
print("examples",[(i,round(float(e(ref[i],P['p9'][i])),1),round(float(e(ref[i],P['rf1'][i])),1)) for i in ids])
a,b=np.load(D+"dark/real.npz")["images"],np.load(D+"dark/rlift.npz")["images"]; r=np.load(D+"dark/real.npz.ref.npy"); q,ql=np.load(D+"dark/real_rf1.npy"),np.load(D+"dark/rlift_rf1.npy"); ds=[63,60,52,85]
grid([[bgr(a[i]) for i in ds],[bgr(b[i]) for i in ds],[col(r[i]) for i in ds],[col(q[i]) for i in ds],[col(ql[i]) for i in ds]],"dark.jpg")
print("dark",[(i,round(float(a[i].mean()),1),round(float(e(r[i],q[i])),1),round(float(e(r[i],ql[i])),1)) for i in ds])
cv2.imwrite("fig/bar.png",cv2.applyColorMap(np.linspace(255,0,512).astype(np.uint8)[None].repeat(24,0),cv2.COLORMAP_INFERNO))
J=json.load(open("data/fig.json")); w=lambda n,h,R: open("data/"+n,"w").write(h+"\n"+"\n".join(" ".join(f"{x:.4g}" for x in l) for l in R)+"\n")
w("chipemu.dat","emu chip",[(x[0],y[0]) for x,y in zip(J["emu_p9"],J["h48_p9"])])
for n in ("p9","q1","rf1"):
    s=np.sort(np.array(J["big_"+n])[:,0]); w(f"cdf_{n}.dat","err frac",[(min(x,60),100*(i+1)/len(s)) for i,x in enumerate(s)])
    w(f"bin_{n}.dat","d lo med hi",[((x*y)**.5,r[2],r[3],r[4]) for x,y,r in zip(J["edges"],J["edges"][1:],J["bin_"+n])])
print("bins n",[r[0] for r in J["bin_p9"]])
A=json.load(open("data/ranges.json")); w("ranges.dat","b prefix patch rprefix rpatch att",[(i,A["plain"]["prefix"][i],A["plain"]["patch"][i],A["rot"]["prefix"][i],A["rot"]["patch"][i],A["plain"]["att"][i]) for i in range(12)])
for n in ("p9","rf1"): print(n,"mean-based: frac<=10%",np.mean(np.array(J["big_"+n])[:,0]<=10).round(3), "scale med abs",np.median(np.abs(np.array(J["big_"+n])[:,1])).round(1))
