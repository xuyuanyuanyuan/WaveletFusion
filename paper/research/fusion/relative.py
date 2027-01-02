"""Relative stock rankings within strata of trailing market exposures and peers. Risk objective and signal scale unchanged."""
from strict_shape import *
def residual(a,y,b):
    f=a.copy()
    for c in y:
        t=b.z(c)
        f-=t*((f*t).sum(1)/b.v.sum(1))[:,None]
    return b.z(f)
def local_score(b,c,z,groups,raw=False):
    if raw:
        r=z-pastgrp(z,groups,b.v,3.)
        return b.z(r,3.)
    n,m=b.shape
    t=np.arange(n)[:,None]*100+groups
    ids=t[b.v].astype(int)
    assert np.min(ids)>=0
    x=z[b.v]
    count=np.bincount(ids)
    mean=np.bincount(ids,x)[ids]/count[ids]
    var=np.bincount(ids,(x-mean)**2)[ids]/count[ids]
    y=np.zeros_like(z)
    y[b.v]=(x-mean)/np.sqrt(var+.05)
    return b.z(y,3.)
def other_context(b,c):
    v=b.v
    ids=np.argsort(np.argsort(np.where(b.v,b.beta,np.inf),axis=1),axis=1)
    for h in [4,10]:c['bucket'+str(h)]=np.where(v,ids*h//v.sum(1,keepdims=True),0)
    p=b.p
    with np.load(p.p/'tape.npz') as io:
        for key in ['sector','cap']:p.t[key]=io[key]
    t=p.t
    c['sector']=t['sector'][b.days];c['industry']=t['industry'][b.days]
    cap=t['cap'][b.days];cap=np.where((cap>0)&np.isfinite(cap)&v,np.log(cap.clip(1.)),np.nan)
    median=np.nanmedian(cap,axis=1)
    c['size']=b.z(np.where(np.isfinite(cap),cap,median[:,None]),3.)
    c['sector120']=b.z(pastgrp(c['raw120'],c['sector'],v))
    c['ind120']=b.z(pastgrp(c['raw120'],c['industry'],v))
    c['size_adj']=residual(c['act'],[c['size']],b)
    r=t['ret'].clip(-.3,.3);d=b.days;u=np.log1p(r)
    index=t['benchmark_tr'];q=np.r_[0.,index[1:]/index[:-1]-1.]
    # Compare long-term relative returns with short-term sensitivities.
    p0=rolling(q,120);cov=rolling(r*q[:,None],120)-rolling(r,120)*p0[:,None]
    b0=(cov/np.maximum(rolling(q**2,120)-p0**2,1.e-8)[:,None]).clip(-1.,3.)
    x=prefix(np.log1p(r)-np.log1p(q)[:,None]*np.vstack([np.zeros_like(b0[:1]),b0[:-1]]))
    c['hedged']=b.z(window(x,d-5,120),3.)
    c['growth']=b.z(c['act']-c['size'])
    c['earn']=b.z(c['raw60']-c['beta60'])
    return c
def combinations(b,c,s):
    z=b.z;y=c['beta60'];x=c['beta240'];neg=c['defence'];t=c['long_down'];pe=c['peer'];a=c['act'];q=c['response']
    n=z(neg+t);long=z(x-y);m=z(s+q+.5*a)
    return dict(locked=m,absolute=z(s+q+long),down=z(s+n),both=z(s+n+long),
        stale=z(s+q+z(n-y)),upside=z(s+z(neg+t-y)),rank=z(s+z(pe+t)+.5*a),size=z(m+c['size']),
        bonus=z(s+q+c['activity']),cap=z(s+n+c['size']),peers=z(s+n+c['sector120']),ind=z(s+n+c['ind120']),
        relative=z(m+c['hedged']),longterm=z(s+n+c['hedged']),vol=z(s+n-c['vol']),large=z(s+q+.5*c['size']),
        capturn=z(s+q+c['growth']),industry=z(m+c['ind120']),cycle=z(m+c['sector120']),sector=z(m+c['sector120']+long))
def bases(b,c,s):
    z=b.z;y=c['beta60']
    for nm,v in combinations(b,c,s).items():
        yield nm,'none',v
        yield nm,'residual',residual(v,[y],b)
        yield nm,'quartile',local_score(b,c,v,c['bucket4'])
        yield nm,'decile',local_score(b,c,v,c['bucket10'])
        yield nm,'industry',local_score(b,c,v,c['industry'],True)
        yield nm,'sector',local_score(b,c,v,c['sector'],True)
        yield nm,'adverse',z(v+(1.-b.common[:,None].clip(0.,1.))*y)
        yield nm,'substitute',z(v-.5*y)
        yield nm,'high',z(v+.5*y)
        yield nm,'peers',z(v+z(pastgrp(v,c['sector'],b.v)))
def setup(k):
    b,c,o,z,e=baseline_info(k);n=len(b.p.step('year'))
    with np.load(VIZ/f'price_{k}.npz') as f:s=np.mean([f[f'stock_{k}_{k}_{sd}'].astype(float) for sd in SEEDS],0)
    return b,other_context(b,c),s,n
def run(k):
    b,c,s,n=setup(k);pm=b.param();q=[];rows=[]
    def evaluate(nm,ctrl,v,how):
        u=reshape(b,v,how)
        return observed_path(b,u,pm,n,dict(pool=k,signal=nm,control=ctrl,how=how))
    ti=time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as ex:
        for nm,ctrl,v in bases(b,c,s):
            for how in ['plain','power','top5','top10','square','hinge']:
                q.append(ex.submit(evaluate,nm,ctrl,v,how))
                if len(q)>12:rows.append(q.pop(0).result())
        for a in q:rows.append(a.result())
    log(k,len(rows),round(time.perf_counter()-ti,1))
    return pd.DataFrame(rows)
def go():
    r=[]
    for k in POOLS:
        f=VIZ/f'strict_s2_{k}.csv.gz'
        if not f.exists():write(run(k),f)
        r.append(pd.read_csv(f));gc.collect()
    raw=pd.concat(r,ignore_index=True)
    z=compare(raw,['signal','control','how'],True)
    cols=['year_ar','year_sr','full_ar','full_sr','second_total']
    print('all',sum(z.year_win==3),sum((z.year_win==3)&(z.full_win==3)))
    print(z.loc[z.year_min.nlargest(5).index,cols].round(2).to_string())
    print(z.loc[z.gain.nlargest(4).index,cols].round(2).to_string())
    s=z[['year_win','full_win','second_win','year_min','full_min','second_min','gain']].copy()
    s.columns=s.columns.get_level_values(0);write(s.reset_index(),OUT/'strict_relative.csv.gz')
if __name__=='__main__':go()
