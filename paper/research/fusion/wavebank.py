"""Causal Haar approximation/detail pairs for stock, activity and group dynamics.
No stock ID, pool label or calendar identity enters the signal.
"""
from books import *
from scipy.special import softmax
from scipy.ndimage import maximum_filter1d
def prefix(x):
    return np.concatenate([np.zeros_like(x[:1],dtype='f8'),np.cumsum(x,axis=0,dtype='f8')])
def window(c,t,h):
    assert t.min()+1>=h
    return c[t+1]-c[t+1-h]
def corr_basis(x,y):
    a=x-x.mean(0)
    b=y-y.mean()
    return a.T@b/np.sqrt(np.maximum((a*a).sum(0)*(b@b),1e-30))
def softwins(x):
    return np.clip(x,*np.nanquantile(x,[.01,.99],axis=0))
def mini_ridge(q,r,n=1.):
    q=q-q.mean(0)
    return np.linalg.solve(q.T@q+np.eye(q.shape[1])*len(q)*n,q.T@r)
def delay_span(x,span,delay):
    den=ema(np.ones(len(x)),span,delay)
    return ema(x,span,delay)/den.reshape((-1,)+(1,)*(x.ndim-1)).clip(1.e-12)
def rolling(x,h):
    t=np.arange(len(x))+1
    c=prefix(x)
    return (c[1:]-c[np.maximum(t-h,0)])/np.minimum(t,h).reshape((-1,)+(1,)*(x.ndim-1))
def pastgrp(z,labels,valid,shrink=5.,exclude=True):
    # Current PIT grouping only. Peer stock averages exclude the queried security.
    result=np.zeros_like(z)
    for j in range(len(z)):
        ok=valid[j]&(labels[j]>=0)
        if ok.sum()<=2:continue
        a=z[j,ok]
        _,g=np.unique(labels[j,ok],return_inverse=True)
        den=(np.bincount(g)[g]+shrink)-float(exclude)
        if a.ndim==1:res=(np.bincount(g,weights=a)[g]-float(exclude)*a)/den
        else:
            res=np.stack([np.bincount(g,weights=y)[g] for y in a.T],-1)
            res=(res-float(exclude)*a)/den[:,None]
        result[j,ok]=res
    return result
def read_context(p):
    with np.load(p.p/'tape.npz',allow_pickle=False) as f:
        add={k:f[k] for k in ('cap','sector','industry','amount','volume','high','low','close')}
    return dict(**p.t,**{k:v for k,v in add.items() if k not in p.t})
def ztail(x,v):
    return standard(x,v,3.)
def wave_pair(x,d,t,scale=None,c=None):
    if c is None:c=prefix(x)
    recent=window(c,t,d)
    older=window(c,t-d,d)
    # Orthonormal normalization within each block, all endpoints retained.
    a=(recent+older)/np.sqrt(2.*d)
    q=(recent-older)/np.sqrt(2.*d)
    if scale is not None:a=a/scale;q=q/scale
    return a,q
def market(p,days):
    t=p.t
    b=t['benchmark_tr']
    r=np.r_[0.,b[1:]/b[:-1]-1.]
    v=t['valid']
    y=t['ret'].clip(-.25,.25)
    eq=np.where(v,y,0.).sum(1)/v.sum(1).clip(1)
    def strength(u,d,idx):
        return window(prefix(u),idx,d)/np.sqrt(window(prefix(u*u),idx,d).clip(1.e-9))
    full=np.arange(250,days[-1]+1)
    idx=days-full[0]
    out={}
    def add(key,val):
        out[key]=np.array(val,dtype=float)[idx]
    z=np.zeros(len(full))
    for d in (60,120,240):z+=strength(r,d,full)/3.
    add('oldtrend',1.+.8*np.tanh(z))
    for name,x in [('idx',r),('eq',eq),('spread',r-eq)]:
        s=np.sqrt(window(prefix(x*x),full,120)/120).clip(.001)
        c=prefix(x)
        approx=[];detail=[];power=[]
        for width in range(1,121):
            a,q=wave_pair(x,width,full,s,c)
            approx.append(a);detail.append(q)
            power.append(np.log1p(q*q))
        for var,vals in [('a',approx),('d',detail),('e',power)]:
            ar=np.stack(vals,1)
            zshort=ar[:,:16].mean(1)
            zwide=ar.mean(1)
            zlong=ar[:,60:].mean(1)
            for typ,vec in [('S',zshort),('W',zwide),('L',zlong)]:
                add(name+'_'+var+typ,vec)
        add(name+'_ma',.5*(strength(x,20,full)+strength(x,120,full)))
        add(name+'_day',x[full])
        add(name+'_fast',strength(x,10,full))
        add(name+'_short',strength(x,40,full))
        add(name+'_vol',s)
        add(name+'_shock',np.log(np.sqrt(window(prefix(x*x),full,10)/10).clip(.0001)/s))
        add(name+'_vel',strength(x,60,full)-strength(x,240,full))
    a=np.where(v,y,0.)
    ds=np.sqrt((a*a).sum(1)/v.sum(1).clip(1)-eq**2)
    add('disp',np.sqrt(rolling(ds*ds,60))[full])
    add('breadth',rolling(((a>0)&v).sum(1)/v.sum(1).clip(1)-.5,20)[full])
    return out
def adaptive_pricing(p,days,features,hs=(5,20),spans=(20,60,180),reg=1.):
    # Estimate each date's cross-sectional response. Store it only at the true exit date.
    v=p.t['valid'][days]
    result={}
    for h in hs:
        lab=p.labels(h)[days].astype(float)
        active=np.isfinite(lab)&v
        coef=np.zeros((len(days),features.shape[-1]));seen=np.zeros(len(days))
        for j in range(len(days)-h-1):
            ok=active[j]
            if ok.sum()<64:continue
            x=features[j,ok].astype(float)
            y=zscore(rankdata(lab[j,ok]))
            coef[j+h+1]=mini_ridge(x,y,reg)
            seen[j+h+1]=1.
        for span in spans:
            est=ema(coef,span)/ema(seen,span)[:,None].clip(1e-12)
            z=np.einsum('tnf,tf->tn',features,est,optimize=True)
            result[(h,span)]=(ztail(z,v),est)
    return result
def raw_bank(p,days,ext=False):
    t=read_context(p);v=t['valid'][days]
    scale=np.sqrt(rolling(t['ret'].clip(-.3,.3)**2,120)[days]).clip(.005,.1)
    r=np.log1p(t['ret'].clip(-.3,.3))
    cap=t['cap'].copy()
    cap[~np.isfinite(cap)|(cap<1.e8)]=np.nan
    lcap=np.log(cap)
    # Impute missing size only at the current close with that day's eligible median.
    csel=lcap[days]
    med=np.nanmedian(np.where(v,csel,np.nan),axis=1)
    csel=np.where(np.isfinite(csel),csel,med[:,None])
    amt=t['amount']
    lam=np.log(np.maximum(np.where(np.isfinite(amt),amt,0.),1.))
    lam=np.where(t['live'],lam,0.)
    for a in range(1,len(lam)):lam[a]=np.where(t['live'][a],lam[a],lam[a-1])
    turn=lam-np.where(np.isfinite(lcap),lcap,lam+5.)
    lgap=np.log(t['overnight'].clip(.7,1.3))
    ldc=np.log(t['intraday'].clip(.7,1.3))
    res={}
    def add(name,q):
        z=ztail(q,v)
        assert np.isfinite(z).all(),name
        res[name]=z.astype('f4')
    add('cap',csel)
    add('amount',rolling(lam,60)[days])
    add('vol',np.log(scale))
    add('turn',rolling(turn,60)[days])
    add('shvol',np.log(np.sqrt(rolling(t['ret'].clip(-.3,.3)**2,10)[days]).clip(.003)/scale))
    add('tilt',rolling(lam,10)[days]-rolling(lam,120)[days])
    add('negvol',np.sqrt(rolling(np.minimum(r,0.)**2,60)[days]))
    add('posvol',np.sqrt(rolling(np.maximum(r,0.)**2,60)[days]))
    b=t['benchmark_tr']
    bb=np.r_[0.,b[1:]/b[:-1]-1.]
    for h in (60,240):
        cov=(rolling(t['ret']*bb[:,None],h)-rolling(t['ret'],h)*rolling(bb,h)[:,None])[days]
        beta=cov/(rolling(bb*bb,h)-rolling(bb,h)**2)[days,None].clip(1e-8)
        add('beta'+str(h),beta)
        add('corr'+str(h),beta/scale)
    for tag,x in [('gap',lgap),('day',ldc),('price',r)]:
        c=prefix(x)
        for d in [5,20,60,120,240]:
            add(tag+str(d),window(c,days,d)/np.sqrt(d))
    c=prefix(r)
    # All widths, no downsampling, each observation belongs to its own endpoint.
    for label,lo,hi,gap in [('micro',1,16,0),('all',1,120,0),('drift',1,120,5)]:
        ap=np.zeros(v.shape);de=ap.copy();pwr=ap.copy();pos=ap.copy();neg=ap.copy()
        var=ap.copy();re=ap.copy()
        for d in range(lo,hi+1):
            a,q=wave_pair(r,d,days-gap,scale,c)
            amp=np.log1p(q*q)
            ap+=np.arcsinh(a);de+=np.arcsinh(q);pwr+=amp
            pos+=np.arcsinh(np.maximum(a,0.))*np.tanh(q)
            neg+=np.arcsinh(a)/(1.+amp)
            var+=np.arcsinh(a)*np.tanh(q)
            re+=np.arcsinh(a)*np.minimum(q,0.)
        for tag,y in [('A',ap),('D',de),('E',pwr),('X',var),('T',neg),('U',pos),('R',re)]:
            add(label+tag,y/(hi+1-lo))
        add(label+'S',ap*scale)
    for key in ['driftA','driftS','driftD','driftT','allA','allD','allX','microD','amount','tilt','beta60']:
        for name,g in [('peer',t['sector']),('industry',t['industry'])]:
            grp=pastgrp(res[key],g[days],v,5.,True)
            add(name+key,grp)
    for k in ('allA','driftA','price5','price20','price60'):
        add('res'+k,res[k]-pastgrp(res[k],t['sector'][days],v,1.,False))
    return res
if __name__=='__main__':
    p=Pool('A')
    days=np.arange(p.start,p.step('val')[-1]+1)
    s=time.perf_counter()
    z=raw_bank(p,days)
    log('bank',len(z),time.perf_counter()-s)
    q=market(p,days)
    log(len(q),sorted(z))
