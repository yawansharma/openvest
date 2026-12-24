"""Controls for the layer test: which way of running Hailo emulator reproduces the saved output, and which "full precision" mode matches the original?"""
import time, numpy as np, tensorflow as tf
from hailo_sdk_client import ClientRunner, InferenceContext
imgs=np.load("holdout.npz")["images"].astype(np.float32)[::12]; ref=np.load("ex_ref.npy").reshape(-1,192,256)[::12]; emu=np.load("emu_p9.npy").reshape(-1,192,256)[::12]
def rep(t,x,t0):
    x=np.asarray(x[0] if isinstance(x,(list,tuple)) else x).reshape(-1,192,256)
    print("CONTROL %s | vs saved: typical %.2f%% | vs original: typical %.2f%% worst %.2f%% | nan %d | %ds"%(t,100*np.median(np.abs(x-emu)/np.maximum(emu,.05)),*[f([100*np.median(np.abs(b-a)[a>.08]/a[a>.08]) for a,b in zip(ref,x)]) for f in (np.median,max)],np.isnan(x).sum(),time.time()-t0),flush=True)
r=ClientRunner(har="p9_q.har"); ds=lambda: tf.data.Dataset.from_tensor_slices((imgs,np.zeros(len(imgs),np.float32)))
with r.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    t=time.time(); rep("Hailo infer()",r.infer(ctx,imgs,batch_size=4),t)
    m=r.get_keras_model(ctx); hm=m._model
    def go(n):
        t=time.time()
        try: rep(n,m.run(ds(),4,4),t)
        except Exception as e: print("CONTROL",n,"failed",repr(e)[:200],flush=True)
    go("run() untouched"); hm.set_lossless(); go("set_lossless"); hm.set_lossy(); go("back to lossy"); hm.set_native(); go("set_native")
    for l in hm.layers.values():
        if hasattr(l,"fully_native"): l.fully_native=False
    go("back from native")
with r.infer_context(InferenceContext.SDK_FP_OPTIMIZED) as ctx: t=time.time(); rep("SDK_FP_OPTIMIZED",r.infer(ctx,imgs,batch_size=4),t)
print("CONTROLS DONE",flush=True)
