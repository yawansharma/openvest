import time, numpy as np, tensorflow as tf
from hailo_sdk_client import ClientRunner, InferenceContext
t=time.time(); r=ClientRunner(har="p9_q.har"); imgs=np.load("holdout.npz")["images"].astype(np.float32)[::12]
with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    m=r.get_keras_model(ctx); print("model",type(m),type(getattr(m,"_model",None)),round(time.time()-t),flush=True)
    m.build(tf.data.Dataset.from_tensor_slices(imgs).batch(4)) if not getattr(m._model,"built",False) else None
    print("built",round(time.time()-t),flush=True)
    hm=m._model; f=lambda: np.asarray(m(tf.constant(imgs),training=False)).reshape(4,192,256)
    t=time.time(); q=f(); print("eager run",round(time.time()-t,1),flush=True)
    e=np.load("emu_p9.npy").reshape(-1,192,256)[::12]; print("same as saved emulator output:",float(np.abs(q-e).max()),flush=True)
    hm.set_lossless(); t=time.time(); n=f(); print("lossless run",round(time.time()-t,1),"vs full precision",flush=True)
    ref=np.load("ex_ref.npy").reshape(-1,192,256)[::12]
    for k,x in (("quantised",q),("lossless",n)):
        print(k,[round(float(np.median(np.abs(b[a>.08]-a[a>.08])/a[a>.08])),3) for a,b in zip(ref,x)],flush=True)
    print("ORDER"," ".join(l.split("/")[-1] for l in hm.flow.toposort()))
