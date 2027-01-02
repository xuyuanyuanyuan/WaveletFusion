"""Point-in-time market and style observations. Calibrations are exploratory, all dates retained."""
from robust import *
from wavebank import wave_pair
from matched import context

def study_inputs(p,days,valid=None):
    t=p.t
    upto=days[-1]+1
    r=t['ret'][:upto].clip(-.3,.3)
    if valid is None:valid=t['valid'][:upto]
    index=t['benchmark_tr'][:upto]
    br=np.r_[0.,index[1:]/index[:-1]-1.]
    avg=np.where(valid,r,0.).sum(1)/valid.sum(1).clip(1)
    spread=np.where(valid,r-avg[:,None],0.)
    disper=np.sqrt((spread**2).sum(1)/valid.sum(1).clip(1))
    z=lambda x:standard(x,valid,3.)
    def beta(h):
        m=rolling(br,h)
        co=rolling(r*br[:,None],h)-rolling(r,h)*m[:,None]
        return co/(rolling(br**2,h)-m*m)[:,None].clip(1.e-8)
    b60=beta(60);b240=beta(240)
    risk=z(b240);recent=z(b60)
    def realized(a):
        # End-of-yesterday signal against today's returns, long-short proxy only.
        # This proxy is never included as a portfolio return.
        return np.r_[0.,(a[:-1]*r[1:]).sum(1)/valid[:-1].sum(1).clip(1)]
    exposure=realized(risk)
    spread60=realized(recent)
    # Five-day open-to-open IC. Date j receives only labels whose exit open is j or earlier.
    raw=np.log1p(r)
    momentum=z(rolling(raw,20)+rolling(raw,60))
    style=z(momentum+risk)
    mom=realized(momentum)
    flow=z(np.log(rolling(r*r,120).clip(1.e-6)))
    stress=realized(flow)
    lp=lambda x:np.log1p(x.clip(-.4,.4))
    ratio=lambda x,h:window(prefix(x),days,h)/np.sqrt(window(prefix(x*x),days,h).clip(1.e-9))
    def peak(x,h):
        logx=lp(x).cumsum()
        high=pd.Series(logx).rolling(h,min_periods=1).max().to_numpy()
        return (high[days]-logx[days])/np.sqrt(rolling(x*x,h)[days]).clip(.0001)
    def pulse(x,h):
        v=rolling(x*x,h)[days]
        return np.sqrt(v/rolling(x*x,240)[days].clip(1e-9))
    def wave(x):
        # Sample every possible width, with no predefined financial period.
        a=prefix(lp(x))
        s=rolling(x*x,120)[days].clip(1.e-9)**.5
        y=[];w=[]
        for d in range(1,121):
            av,df=wave_pair(None,d,days,s,a)
            y.append(np.arcsinh(av));w.append(np.arcsinh(df))
        return np.array(y).mean(0),np.array(w).mean(0)
    def measures(x):
        a,d=wave(x)
        u=.5*(ratio(x,20)+ratio(x,60))
        v=.5*(ratio(x,60)+ratio(x,120))
        q=peak(x,120)
        return dict(wave=a,change=d,fast=u,slow=v,peak=q)
    def historical(x,h):
        y=p.labels(h)[:upto].astype(float);use=np.isfinite(y)&valid
        y=np.where(use,y,0.)
        avg=standard(rankdata(np.where(use,y,np.nan),nan_policy='omit',axis=1),use)
        zz=standard(rankdata(np.where(use,x,np.nan),nan_policy='omit',axis=1),use)
        ic=(avg*zz).sum(1)/use.sum(1).clip(1)
        past=np.zeros(len(r));past[h+1:]=ic[:-h-1]
        return past
    bias=historical(risk,5)
    continuation=historical(style,5)
    v=valid.sum(1).clip(1)
    posit=(valid&(rolling(raw,60)>0)).sum(1)/v
    out={}
    for key,a in [('index',br),('market',avg),('beta',exposure),('recent',spread60),('price',mom),('risk',stress)]:
        for label,b in measures(a).items():
            out[key+'_'+label]=b
    out['breadth']=posit[days]
    out['ic5']=rolling(bias,40)[days]
    out['ic5mix']=rolling(continuation,40)[days]
    out['ic5slow']=rolling(bias,80)[days]
    out['ic5fast']=rolling(bias,20)[days]
    out['isvol']=pulse(br,20)
    out['dispersion']=pulse(disper,60)
    out['dispersion120']=pulse(disper,120)
    out['mean_ratio']=np.sqrt(rolling(br*br,60)[days]/rolling(disper*disper,60)[days].clip(1.e-8))
    out['pressure']=np.sqrt(rolling(disper*disper,120)[days])*100
    out['beta_ratio']=np.sqrt(rolling(exposure**2,120)[days]/rolling(disper**2,120)[days].clip(1e-9))
    assert np.isfinite(np.stack(list(out.values()))).all()
    return out

def describe():
    seq=[]
    for k in POOLS:
        p=Pool(k)
        d=np.arange(p.d.searchsorted('2024-01-01')-1,dates(p,'full')[-1]+1)
        t=study_inputs(p,d)
        a=pd.DataFrame(dict(date=p.d[d+1],signal=p.d[d],pool=k,**t))
        seq.append(a)
        j=d[len(d)//2]
        keep=study_inputs(p,d[d<=j])
        # Curve starts are identical under truncation, including the exit clock.
        err=max(np.max(abs(v-t[n][:len(v)])) for n,v in keep.items())
        log(k,len(d),err)
        assert err<1e-8
    u=pd.concat(seq,ignore_index=True)
    write(u,VIZ/'observables.csv.gz')
    monthly=u.groupby(['pool',u.date.str[:7]]).mean(numeric_only=True).reset_index()
    write(monthly,OUT/'risk_monthly.csv')
    print(monthly[monthly.date>='2025-07'][['pool','date','beta_wave','index_wave','risk_wave','ic5','ic5mix','breadth','index_peak','pressure','dispersion120','mean_ratio']].round(3).to_string(index=False))
if __name__=='__main__':describe()
