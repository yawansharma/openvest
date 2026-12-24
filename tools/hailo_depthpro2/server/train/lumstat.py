import numpy as np, cv2, sys
R="/var/tmp/dp2s_dp2s/"
z=np.load(R+"train/small.npz"); b,o,v=z["blob"],z["off"],z["val"]
l=np.array([cv2.imdecode(b[o[i]:o[i+1]],1).mean() for i in range(len(v))])
c=np.load(R+"work/calib_256x192.npz")["images"]; k=c.mean((1,2,3))
for n,x in (("train",l[~v]),("val",l[v]),("calib",k),("calib used as score 5::32",k[5::32])): print(n,len(x),"| <12:",(x<12).sum(),"<20:",(x<20).sum(),"<40:",(x<40).sum(),"| pct 1,5,25,50:",np.percentile(x,[1,5,25,50]).round(1))
