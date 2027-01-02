"""Causal decompositions for market sensitivity, trend and participation.
The market and stock use the same scale endpoints. Beta uses historical returns only.
"""
from wavebank import *
from scipy.signal import lfilter
def cross_scale(p,days,widths=None,activity=True,step=1,include_raw=True,collect=False):
    t=read_context(p)
    v=t['valid'][days]
    b=t['benchmark_tr']
    r=t['ret'].clip(-.3,.3)
    br=np.r_[0.,b[1:]/b[:-1]-1.]
    a=t['amount']
    act=np.where(np.isfinite(a)&(a>1)&t['live'],np.log(a.clip(1.)),np.nan)
    for i in range(1,len(act)):
        act[i]=np.where(np.isfinite(act[i]),act[i],act[i-1])
    act=np.where(np.isfinite(act),act,0.)
    x=prefix(np.log1p(r))
    ca=prefix(act)
    c=prefix(r)
    cb=prefix(br)
    both=prefix(np.column_stack([r,br]))
    vol=np.sqrt(rolling(r*r,120)).clip(.005,.10)
    n=len(days)
    output={}
    def put(tag,val,sat=3.):
        std=standard(val,v,sat)
        assert np.isfinite(std).all(),tag
        output[tag]=std.astype('f4')
    # Trailing OLS coefficients, including a known 120-day reference control.
    vv=t['valid'];all_names=t['live']
    def response(a,m,h,mask=None):
        if mask is None:
            hm=rolling(m,h)
            h2=rolling(m*m,h)-hm*hm
            cov=rolling(a*m[:,None],h)-hm[:,None]*rolling(a,h)
            return cov/h2[:,None].clip(1.e-8)
        num=rolling(a*m[:,None]*mask,h)
        den=rolling(m[:,None]**2*mask,h)
        count=rolling(mask,h)
        mean=rolling(m[:,None]*mask,h)
        return (num-mean*rolling(a*mask,h)/count.clip(.02))/(den-mean*mean/count.clip(.02)).clip(1.e-8)
    for h in [20,60,120,240]:
        coef=response(r,br,h)
        put(f'b{h}',coef[days])
        put(f'c{h}',coef[days]/vol[days])
        put(f'r{h}',window(x,days,h))
        put(f'act{h}',window(ca,days,h)/h)
        if h in (60,120,240):
            for flag,sel in [('up',br>0),('down',br<0)]:
                z=response(r,br,h,(sel[:,None]&all_names))
                put(flag+str(h),z[days])
                if flag=='up':up=z
                else:put('skew'+str(h),(up-z)[days])
        if h==120:
            cbeta=response(t['ret'],br,h,all_names)
            num=rolling(all_names,h)*h
            shr=np.where(num<20,1.,(num*cbeta+20.)/(num+20.))
            put('bexact',shr[days],None)
            hedge=r-np.vstack([np.ones(r.shape[1]),shr[:-1]])*br[:,None]
            put('resid',rolling(hedge,120)[days])
            put('rvol',np.sqrt(rolling(hedge**2,120)[days]))
    c_vol=prefix(act-np.log(np.clip(t['cap'],1.,1.e14))) if np.isfinite(t['cap']).all() else None
    put('activity',window(ca,days,10)/10-window(ca,days,120)/120)
    put('active_s',window(ca,days,5)/5-window(ca,days,60)/60)
    put('active_m',window(ca,days,20)/20-window(ca,days,120)/120)
    put('active_l',window(ca,days,60)/60-window(ca,days,240)/240)
    put('risk',np.log(vol[days]))
    put('volup',np.log(np.sqrt(rolling(r**2,15)[days]).clip(.002)/vol[days]))
    put('voldown',np.sqrt(rolling(np.minimum(r,0.)**2,60)[days]))
    put('gap',rolling(np.log(t['overnight'].clip(.7,1.3)),120)[days])
    put('day',rolling(np.log(t['intraday'].clip(.7,1.3)),120)[days])
    put('dd',x[days+1]-maximum_filter1d(x,size=120,axis=0,origin=59,mode='nearest')[days+1])
    if include_raw:
        for nm in ['bexact','b240','act60','act120','activity','r120','r240','volup']:
            for j,g in [('P',t['sector']),('I',t['industry'])]:
                put(j+nm,pastgrp(output[nm],g[days],v))
        put('gapBeta',output['gap']-output['day'])
    spans=[(1,4),(5,16),(17,48),(49,120)]
    accum={}
    buckets=[]
    if widths is None:widths=np.arange(1,121,step)
    widths=np.asarray(widths)
    # No decimation. A bank of all widths can also be pooled in log-scale neighborhoods.
    for u,(lo,hi) in enumerate(spans):
        use=widths[(widths>=lo)&(widths<=hi)]
        if len(use)==0:continue
        row=defaultdict(lambda:np.zeros(v.shape,dtype='f8'))
        for d in use:
            ax,dx=wave_pair(None,d,days-5,None,x)
            sc=vol[days-5]
            A=np.arcsinh(ax/sc)
            D=np.arcsinh(dx/sc)
            row['trend']+=A
            row['return']+=A*sc
            row['change']+=D
            row['rawchange']+=D*sc
            row['energy']+=np.log1p((dx/sc)**2)
            row['pair']+=np.maximum(A,0.)*np.tanh(D)
            qv=wave_pair(None,d,days,None,ca)[1]*np.sqrt(2./d)
            row['trade']+=qv
            row['join']+=A*np.tanh(qv)
            row['dtrade']+=D*np.tanh(qv)
            row['ratio']+=A/(1.+np.abs(D))
        for tag,arr in row.items():
            put(f'{tag}{u}',arr/len(use))
            if tag not in accum:accum[tag]=np.zeros_like(arr)
            accum[tag]+=arr
        buckets.append(u)
    for tag,arr in accum.items():put(tag,arr/len(widths))
    del accum
    # Rolling regression of each band on its own market counterpart.
    # h=120 and largest d=120 need 359 past daily returns. All fits start later.
    for u,(lo,hi) in enumerate(spans):
        use=widths[(widths>=lo)&(widths<=hi)]
        if len(use)==0:continue
        tt=np.arange(days[0]-119,days[-1]+1)
        assert tt[0]-2*hi+1>=0 and (np.diff(days)==1).all()
        # Interpretable local co-movement from time-pooled products.
        for kind in ['high','low']:
            z=np.zeros((len(tt),r.shape[1]));g=np.zeros(len(tt))
            for d in use:
                if kind=='high':
                    stock=(both[tt+1]-2*both[tt+1-d]+both[tt+1-2*d])/np.sqrt(2*d)
                else:
                    stock=(both[tt+1]-both[tt+1-2*d])/np.sqrt(2*d)
                m=stock[:,-1]
                z+=stock[:,:-1]*m[:,None]
                g+=m*m
            yh=rolling(z,120)[119:]/rolling(g,120)[119:,None].clip(1e-10)
            put(kind+str(u),yh)
            if kind=='high':put('rho'+str(u),yh/vol[days])
    for kind in ['high','low','rho']:
        put(kind,sum(output[kind+str(u)] for u in buckets))
    if include_raw:
        for nm in ['trend','return','change','trade','high','low','pair','join','dtrade']:
            for j,g in [('P',t['sector']),('I',t['industry'])]:
                put(j+nm,pastgrp(output[nm],g[days],v))
    return output
def direct_beta(p,days):
    ref=funcs('budget_beta','betavec')
    return pack(p,days,[ref.betavec(p.t,i,p.ids[i]) for i in days])
def check_trunc(p,days,x):
    # Direct comparison against the archived 120 day reference and raw recomputation.
    y=direct_beta(p,days)
    print(p.key,'beta diff',abs(x['bexact']-standard(y,p.t['valid'][days])).max())
    np.testing.assert_allclose(x['bexact'],standard(y,p.t['valid'][days]),atol=3.e-6,rtol=1e-6)
    for i in (0,len(days)//2,-1):
        end=days[i]-5+1
        raw=np.log1p(p.t['ret'][:end].clip(-.3,.3))
        q=np.zeros(raw.shape[1]);a=q.copy()
        vol=np.sqrt(np.mean(p.t['ret'][end-120:end].clip(-.3,.3)**2,axis=0)).clip(.005,.10)
        for d in range(1,121):
            xi=raw[-d:].sum(0);prev=raw[-2*d:-d].sum(0)
            q+=np.arcsinh((xi-prev)/(np.sqrt(2*d)*vol))
            a+=np.arcsinh((xi+prev)/(np.sqrt(2*d)*vol))*vol
        for tag,val in [('return',a),('change',q)]:
            z=standard(val[None],p.t['valid'][[days[i]]],3.)
            np.testing.assert_allclose(x[tag][i],z[0],atol=2.e-6)
if __name__=='__main__':
    for k in sys.argv[1:] or POOLS:
        p=Pool(k);days=dates(p,'year')
        ti=time.perf_counter()
        x=cross_scale(p,days)
        log(k,len(x),time.perf_counter()-ti)
        check_trunc(p,days,x)
        del p,x;gc.collect()
