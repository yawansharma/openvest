"""Same two CPU jobs as bench_cpu_parts.py (left/right correlation over 24 shifts; one lookup level) but in C with 4 threads (OpenMP), called from Python.  Random numbers, real shapes."""
import ctypes, os, subprocess, tempfile, time, numpy as np
SRC = r'''
#include <math.h>
#include <string.h>
// feature maps channel-last (H,W,C) float; out (H,W,D)
void band_corr(const float*fl,const float*fr,float*out,int H,int W,int C,int D){
 #pragma omp parallel for schedule(static)
 for(int y=0;y<H;y++) for(int x=0;x<W;x++){ const float*a=fl+((long)y*W+x)*C;
  for(int d=0;d<D;d++){ float s=0; if(x>=d){const float*b=fr+((long)y*W+x-d)*C; for(int c=0;c<C;c++) s+=a[c]*b[c];} out[((long)y*W+x)*D+d]=s; } }
}
// vol (H,W,Dp,V) padded 5 each side along Dp; disp (H,W); out (H,W,9,V): linear interpolation of 9 taps around disp
void lookup(const float*vol,const float*disp,float*out,int H,int W,int Dp,int V){
 #pragma omp parallel for schedule(static)
 for(long p=0;p<(long)H*W;p++){ float d=disp[p]; int f=(int)floorf(d); float a=d-f; const float*v=vol+p*Dp*V; float*o=out+p*9*V;
  for(int k=0;k<9;k++){ int i=f+5-4+k; if(i<0)i=0; if(i>Dp-2)i=Dp-2; const float*s0=v+(long)i*V,*s1=s0+V; for(int c=0;c<V;c++) o[k*V+c]=s0[c]*(1-a)+s1[c]*a; } }
}
'''
d = tempfile.mkdtemp(); open(d + "/p.c", "w").write(SRC)
subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", d + "/p.c", "-o", d + "/p.so", "-lm"]); lib = ctypes.CDLL(d + "/p.so")
H, W, C, D, V = 112, 168, 224, 24, 28; rng = np.random.default_rng(0)
fl = rng.standard_normal((H, W, C), dtype=np.float32); fr = rng.standard_normal((H, W, C), dtype=np.float32); out = np.empty((H, W, D), np.float32)
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
def T(f, n=10):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1000
print(f"C band correlation: {T(lambda: lib.band_corr(P(fl), P(fr), P(out), H, W, C, D), 5):.1f} ms")
for lv, Dl in (("level 1", D), ("level 2", D // 2)):
    vol = rng.standard_normal((H, W, Dl + 10, V), dtype=np.float32); disp = rng.uniform(1, Dl - 4, (H, W)).astype(np.float32); o = np.empty((H, W, 9, V), np.float32)
    print(f"C lookup {lv}: {T(lambda: lib.lookup(P(vol), P(disp), P(o), H, W, Dl + 10, V)):.1f} ms")
