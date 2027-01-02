"""Supplementary risk experiment. Fit the rule using only the three earlier half-years."""
from books import *
from wavebank import window,rolling,prefix,pastgrp
from concurrent.futures import ThreadPoolExecutor
PROTECT=['index','market','trend','breadth','relative','memory','blend']
STYLES=['budget','exposure','both']
def danger(p,days):
    d=p.t;r=d['ret'].clip(-.3,.3);valid=d['valid']
    idx=d['benchmark_tr']
    br=np.r_[0.,np.diff(np.log(idx))]
    def trend(x,h):
        s=window(prefix(x),days,h)
        v=np.sqrt(window(prefix(x*x),days,h)).clip(.001)
        return s/v
    def highdraw(x,h):
        a=np.cumsum(x)
        peak=pd.Series(a).rolling(h).max().to_numpy()[days]
        return (peak-a[days])/np.sqrt(rolling(x*x,h)[days]).clip(.003)
    def prob(x):return np.clip(.5+.5*np.tanh(x),0.,1.)
    # A continuous fall below the recent peak; common volatility burst.
    dr=highdraw(br,120);vol=np.log(rolling(br*br,12)[days].clip(1.e-7)/rolling(br*br,120)[days].clip(1.e-7))*.5
    index=prob((dr-6.)/3.+vol)
    market=prob(2.*vol-.7)
    t=prob(-.5*(trend(br,60)+trend(br,120))-.4)
    total=rolling(np.log1p(r),60)
    frac=(valid&(total>0.)).sum(1)/valid.sum(1).clip(1)
    breadth=prob((.45-frac[days])*6.)
    # Historical cross-sectional continuation. A decision at t uses yesterday's
    # rank and today's settled close-to-close returns. Never use next-day data.
    c=standard(total,valid,3.)
    obs=np.zeros(len(br));obs[1:]=(c[:-1]*r[1:]).sum(1)/valid[:-1].sum(1).clip(1)
    rel=prob(-trend(obs,60)-.5)
    # Continuous average over all 1..120 half-widths of the market approximation.
    u=prefix(br);s=rolling(br*br,120)[days].clip(1.e-8)**.5
    past=np.array([window(u,days,2*j)/(s*np.sqrt(2*j)) for j in range(1,121)])
    mem=prob(-past.mean(0)-.5)
    out=dict(index=index,market=market,trend=t,breadth=breadth,relative=rel,memory=mem,
        blend=(index+market+t+breadth+rel+mem)/6)
    assert all(np.isfinite(q).all() for q in out.values())
    return out
def jobs():
    yield 'baseline','none','none',0.
    for key in PROTECT:
        for sty in STYLES:
            for strength in (.35,.7):
                name=f'{key}_{sty}_{round(100*strength)}'
                yield name,key,sty,strength
def guard_params(b,z,c,h,config):
    nm,key,sty,a=config
    q=h[key]*a if key!='none' else np.zeros(b.n)
    pm=b.param(1.-q if sty in ('both','budget') else 1.,12.)
    x=z.copy()
    if sty in ('both','exposure'):
        x=x-q[:,None]*c['response']
    return b.z(x),pm
def run_guard(b,c,h,stock,conf):
    raw=stock+c['response']+.5*c['act']
    return guard_params(b,raw,c,h,conf)
def guard_choice():
    obj=json.loads((OUT/'supplement_lock.json').read_text(encoding='utf8'))
    assert obj['code']==sha(Path(__file__))
    return next(c for c in jobs() if c[0]==obj['name'])
def parameters(b):
    return dict(original=b.param(),unit=b.param(1.,6.),tilt=b.param(1.5,12.),flat=b.param(1.,12.),tight=b.param(1.,12.,gamma=.18))
def guard_policy(b,conf):
    nm,key,sty,a=conf
    q=danger(b.p,b.days)[key]*a if key!='none' else np.zeros(b.n)
    return b.param(1.-q if sty in ('both','budget') else 1.,12.)
def get_earlier(phase,k):
    from energy import matched_matrix,net_for,router_state,energy_score
    b,pp,c=matched_matrix(phase,k)
    h=danger(b.p,b.days)
    out=[];tasks=[];ti=time.perf_counter()
    # Local sources only on development windows; all three seeds separately.
    def run(stock,sd,cfg):
        z,pm=run_guard(b,c,h,stock,cfg)
        record0=record(b,z,pm)
        return dict(config=cfg[0],phase=phase,pool=k,seed=sd,target=pm[:,0].mean(),**record0)
    with ThreadPoolExecutor(max_workers=4) as g:
        for sd in SEEDS:
            n=net_for(phase,k,sd,'main')
            stock=energy_score(router_state(pp,b,n))
            for cfg in jobs():
                tasks.append(g.submit(run,stock,sd,cfg))
        out=[q.result() for q in tasks]
    log(k,phase,len(out),round(time.perf_counter()-ti,2))
    return out
def select():
    results=[]
    for ph in ['24a','24b','val']:
        for k in POOLS:
            results+=get_earlier(ph,k)
            gc.collect()
    raw=pd.DataFrame(results)
    write(raw,OUT/'supplement_early.csv.gz')
    grouped=raw.groupby(['config','phase','pool']).mean(numeric_only=True)
    by=grouped.groupby(['config','phase']).mean()
    tab=by.groupby('config').mean()
    tab['worst']=by.sr.groupby(level=0).min()
    tab['quality']=.75*tab.sr+.25*tab.worst-.02*tab.mdd
    tab=tab.sort_values('quality',ascending=False)
    write(tab.reset_index(),OUT/'supplement_rank.csv')
    print(tab.head(7).round(3).to_string(),flush=True)
    print(tab.loc[['baseline']].round(3).to_string(),flush=True)
    lock('supplement_lock',dict(name=tab.index[0],formula='0.75 mean market-half SR + 0.25 worst half mean SR - 0.02 mean MDD in percentage points',
         validation=['24a','24b','val'],local_seeds=SEEDS,n=len(tab),code=sha(Path(__file__)),protocol=sha(ROOT/'risk_protocol.md'),
         primary=sha(OUT/'primary_lock.json')))
if __name__=='__main__':select()
