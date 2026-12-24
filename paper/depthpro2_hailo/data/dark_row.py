"""Add a sixth row (the build with dark calibration pictures) to fig/dark.jpg, with the colours of the rows already there"""
import numpy as np, cv2
D="/home/admin/navigation/models/depthpro2/eval/dark/"; J=cv2.imread("/home/admin/.claude/jobs/b4754975/tmp/dark_old.jpg"); im=np.load(D+"real.npz")["images"]; ref=np.load(D+"real.npz.ref.npy").astype(np.float32)
lut=cv2.applyColorMap(np.arange(256,dtype=np.uint8)[:,None],cv2.COLORMAP_INFERNO)[:,0].astype(int); cell=lambda r,c:J[198*r:198*r+192,262*c:262*c+256]; idx=[]
for c in range(4):
    p=cell(0,c)[:,:,::-1].astype(float); d=[np.abs(p-q).mean() for q in im]; idx.append(int(np.argmin(d))); print("frame",idx[-1],"difference",round(min(d),2),"brightness",round(im[idx[-1]].mean(),1))
level=lambda a:((a[:,:,None,:].astype(int)-lut)**2).sum(-1).argmin(-1)
x=np.concatenate([ref[i].ravel() for i in idx]); y=np.concatenate([level(cell(2,c)).ravel() for c in range(4)]); F=537/656
best=min(((np.abs(np.polyval(k:=np.polyfit(f(x),y,1),f(x))-y)[(y>3)&(y<250)].mean(),n,k) for n,f in (("inverse",lambda v:v),("log",lambda v:np.log(np.maximum(v,1e-3))),("metres",lambda v:F/np.maximum(v,.03)))),key=lambda t:t[0]); print("colour rule",best)
f={"inverse":lambda v:v,"log":lambda v:np.log(np.maximum(v,1e-3)),"metres":lambda v:F/np.maximum(v,.03)}[best[1]]; draw=lambda v:cv2.applyColorMap(np.clip(np.polyval(best[2],f(v)),0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
o=np.full((198*5+192,J.shape[1],3),255,np.uint8); o[:J.shape[0]]=J; q=np.load(D+"real_rf1d.npy").astype(np.float32)
for c,i in enumerate(idx):
    o[990:1182,262*c:262*c+256]=draw(q[i]); k=ref[i]>.08; print("rf1d error",round(float(100*np.median(np.abs(q[i][k]/ref[i][k]-1))),1),"check: redrawn original differs by",round(float(np.abs(draw(ref[i]).astype(float)-cell(2,c)).mean()),1))
cv2.imwrite("fig/dark.jpg",o,[1,93])
