"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def betavec(tape,i,ids):
 assert i>=120
 q=slice(i-119,i+1)
 g=tape['benchmark_tr'][i-120:i+1]
 b=np.diff(g)/g[:-1]
 r=tape['ret'][q,ids].astype('f8')
 w=tape['live'][q,ids].astype('f8')
 n=w.sum(0)
 a=(r*w).sum(0)/n.clip(1);mb=(w*b[:,None]).sum(0)/n.clip(1)
 bm=(b[:,None]-mb)*w
 d=(bm*bm).sum(0)
 direct=(bm*(r-a)*w).sum(0)/d.clip(1.e-10)
 val=(direct*n+20.)/(n+20.)
 val[(n<20)|(d<1.e-8)]=1.
 assert len(val)==len(ids) and np.isfinite(val).all()
 return val
