"""Local Alpha158 features from WMS tape data, using the Qlib default formula families.
A rolling calculation never reads beyond that day's close. Missing daily fields
are carried forward within a name, missing initial history uses neutral fill.
"""
from pathlib import Path
import time, sys, json, hashlib, gc
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
D=Path(__file__).resolve().parent
import os
P=Path(os.environ.get('NIGHT_ROOT',next(q for q in Path(__file__).resolve().parents if q.name=='research')/'inputs'))/'main/latest/panels'
NAMES=dict(A='CSI300',B='CSI500',C='SP500')
R=D/'results'
R.mkdir(exist_ok=True)
def digest(f):
    with f.open('rb') as fd: return hashlib.file_digest(fd,'sha256').hexdigest()
def carry(x,base=1.):
    x=x.copy()
    for j in range(len(x)):
        ok=np.isfinite(x[j])&(x[j]>0)
        x[j]=np.where(ok,x[j],x[j-1] if j else base)
    return x

def norm(x,mask):
    ok=np.isfinite(x)&mask
    tmp=np.where(ok,x,0.)
    count=ok.sum(1,keepdims=True).clip(1)
    ctr=np.where(ok,x-tmp.sum(1,keepdims=True)/count,0.)
    z=ctr/np.maximum(np.sqrt(np.square(ctr).sum(1,keepdims=True)/count),1.e-10)
    return z.clip(-5,5).astype('f4')

def block(data):
    o,c,h,l,w,v=[carry(x) for x in data]
    small=1.e-12
    spread=h-l
    top=h-np.maximum(o,c)
    bottom=np.minimum(o,c)-l
    diff=2*c-h-l
    yield from [(c-o)/o,spread/o,(c-o)/(spread+small),top/o,top/(spread+small),
                bottom/o,bottom/(spread+small),diff/o,diff/(spread+small),o/c,h/c,l/c,w/c]
    prior=lambda a:np.concatenate([a[:1],a[:-1]])
    dv=v-prior(v)
    dc=c-prior(c)
    logv=np.log1p(v)
    ratio=c/prior(c)
    volratio=np.log1p(v/prior(v))
    impulse=np.abs(ratio-1)*v
    for n in (5,10,20,30,60):
        def win(u):
            return sliding_window_view(np.pad(u,((n-1,0),(0,0)),mode='edge'),n,axis=0)
        def mean(u):return win(u).mean(-1)
        def corr(a,b):
            a0=win(a)-mean(a)[...,None]
            b0=win(b)-mean(b)[...,None]
            num=(a0*b0).sum(-1)
            den=np.sqrt(np.square(a0).sum(-1)*np.square(b0).sum(-1))
            return np.divide(num,den,out=np.zeros_like(num),where=den>1.e-12)
        cw=win(c)
        hc=win(h)
        lc=win(l)
        m=cw.mean(-1)
        slope_x=np.arange(n)-(n-1)*.5
        dev=cw-m[...,None]
        ss=slope_x@slope_x
        slope=(dev*slope_x).sum(-1)/ss
        rsq=slope**2*ss/np.maximum((dev*dev).sum(-1),1.e-15)
        del dev
        hi=hc.max(-1)
        lo=lc.min(-1)
        rank=((cw<c[...,None]).sum(-1)+((cw==c[...,None]).sum(-1)+1)*.5)/n
        vmax=hc.argmax(-1)+1
        vmin=lc.argmin(-1)+1
        q1,q2=np.quantile(cw,[.8,.2],axis=-1)
        yield from [np.concatenate([np.repeat(c[:1],n,axis=0),c[:-n]])/c,m/c,cw.std(-1,ddof=1)/c,
                    slope/c,rsq,(c-m-slope*(n-1)*.5)/c,hi/c,lo/c,q1/c,q2/c,rank,(c-lo)/(hi-lo+small),
                    vmax/n,vmin/n,(vmax-vmin)/n,corr(c,logv),corr(ratio,volratio)]
        up=mean(dc>0)
        down=mean(dc<0)
        yield from [up,down,up-down]
        def direction(d):
            plus=win(d.clip(0)).sum(-1)
            minus=win((-d).clip(0)).sum(-1)
            den=plus+minus+small
            return plus/den,minus/den,(plus-minus)/den
        yield from direction(dc)
        yield from [mean(v)/(v+small),win(v).std(-1,ddof=1)/(v+small),win(impulse).std(-1,ddof=1)/(mean(impulse)+small)]
        yield from direction(dv)

def prepare(k):
    path=P/NAMES[k]/'tape.npz'
    final=R/f'{k}_alpha158.npy'
    meta=final.with_suffix('.json')
    if meta.exists():
        info=json.loads(meta.read_text('utf8'))
        if digest(path)==info['tape'] and info['code']==digest(Path(__file__)) and digest(final)==info['features']:
            print(k,'cached Alpha158',flush=True)
            return
    t=time.perf_counter()
    with np.load(path) as z:
        valid=z['valid']
        names=['open','close','high','low','vwap','volume']
        start=np.searchsorted(z['date'],'2023-09-27')-19
        end=np.searchsorted(z['date'],'2026-12-16')
        # Before rolling history starts we need 61 additional closes.
        off=start-61
        assert off>=0
        data=[z[j][off:end] for j in names]
        n=valid.shape[1]
        use=valid[start:end]
        measured=z['vwap_quality'][start:end][use]
        dates=z['date'][[start,end-1]]
    tmp=final.with_suffix('.working.npy')
    output=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(158,len(use),n))
    for i in range(0,n,36):
        sub=slice(i,i+36)
        for j,u in enumerate(block([x[:,sub] for x in data])):
            output[j,:,sub]=u[61:]
        assert j==157
        if i%180==0:print(k,'feature block',i,n,round(time.perf_counter()-t,1),flush=True)
    del data
    for j in range(158):
        output[j]=norm(output[j].astype('f8'),use)
        assert np.isfinite(output[j]).all() and not (output[j][~use]!=0).any()
    output.flush()
    del output
    tmp.replace(final)
    meta.write_text(json.dumps(dict(tape=digest(path),features=digest(final),code=digest(Path(__file__)),
                  offset=int(start),stop=int(end),range=dates.tolist(),n=int(n),measured_vwap_share=float((measured>0).mean())),indent=2),'utf8')
    print(k,'features done',round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    for k in (sys.argv[1:] or 'ABC'):
        prepare(k)
        gc.collect()
