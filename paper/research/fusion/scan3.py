"""Whole-model diagnostics. No splice by target or post-hoc direction in the unified rule."""
from scales import *
import argparse
from concurrent.futures import ThreadPoolExecutor
def local_inputs(k,phase):
    p=Pool(k)
    phases={'24a':('2024-01-01','2024-06-30'),'24b':('2024-07-01','2024-12-31'),'25a':('2025-01-01','2025-06-30')}
    if phase in phases:
        lo,hi=phases[phase]
        a=np.flatnonzero((p.d>=lo)&(p.d<=hi))-1
        book=Book(p,a,anchors=(phase=='25a'))
    else:book=Book(p,phase,anchors=True)
    days=book.days
    s=cross_scale(p,days)
    m=market(p,days)
    if hasattr(book,'Q'):
        s.update(Q=book.Q,fac=book.fac,input=book.input,text=book.text,clock=book.clock)
    s['prior']=book.flat([trend.trend_at(p.t,i,p.ids[i],-np.ones(len(p.ids[i])))[0] for i in days])
    s['none']=np.zeros(book.shape)
    s['liq']=book.z(s['Iact60']+s['act60'])
    s['wave']=book.z(s['return']+s['change'])
    s['group']=book.z(s['return']+s['Itrend']+s['Iact60'])
    s['deriv']=book.z(s['change']+s['activity'])
    s['both']=book.z(s['change']+s['activity']+s['Iact60'])
    s['joint']=book.z(s['return']+s['change']+s['activity']+s['Iact60'])
    s['bull']=book.z(s['b240']+s['Iact60'])
    s['flow']=book.z(s['activity']+s['Iact60'])
    s['volBeta']=book.z(s['b240']+s['bexact']+s['high'])
    s['prior2']=book.z(s['b240']+s['activity']+s['Iact60'])
    return book,s,m
def levels_for(book,m):
    a=book.days
    v=np.ones(book.n)
    x=book.p.t['benchmark_tr'];r=np.r_[0.,x[1:]/x[:-1]-1.]
    # Same curve as oldtrend, with partial adjustment toward a neutral target.
    q=m['oldtrend']
    smooth=1.+.6*np.tanh(m['idx_aW']-m['idx_dW'])
    values=dict(common=book.common,one=v,two=2.*v,bull=1.25*v,tilt=1.5*v,trend=q,modest=.5+.5*q,wave=smooth)
    return {k:book.param(lv=f,bp=6.) for k,f in values.items() if np.isfinite(f).all()}
def comp(d):
    req=pd.read_csv(OUT/'archive_references.csv')
    a=req[req.scope=='evening'].copy()
    a['pool']=a.direction.str[-1]
    env=a.groupby('pool')[['ar','sharpe']].max()
    m=d.pivot(index=['signal','rule','bp'],columns='pool',values=['ar','sr','mdd','beta','to'])
    if len(m.columns)<15:return
    def fit(v,u):
        h=np.minimum((m.sr-u),np.log((100.+m.ar)/(100.+v))*4.)
        score=h.min(1)
        return score
    sr=fit(np.array([31.046,57.374,62.628]),np.array([1.756,2.122,2.84]))
    allwin=fit(env.ar.values,env.sharpe.values)
    print('all 3 win main',int((sr>0).sum()),'evening',int((allwin>0).sum()))
    for v in (sr,allwin):print(m.loc[v.nlargest(7).index][['ar','sr','beta']].round(3).to_string())
def run(k,phase,raw=False):
    book,s,m=local_inputs(k,phase)
    log('ready',k,phase,len(s))
    pars=levels_for(book,m)
    tests=[(name,rule,bp) for name in s for rule in (['bull','trend','two'] if not raw else ['one','common','bull','trend','two','tilt','modest','wave']) if rule in pars for bp in (6.,12.)]
    zs={nm:book.z(x) for nm,x in s.items()}
    def sim(conf):
        name,rule,bp=conf
        pm=pars[rule].copy();pm[:,1]=bp
        u=book.fast(zs[name],pm)
        g=u[:,0];r=book.market
        return dict(signal=name,rule=rule,bp=bp,pool=k,phase=phase,ar=ar(g),sr=sr(g),mdd=mdd(g),
                    beta=np.cov(g,r)[0,1]/np.var(r,ddof=1),to=u[:,1].mean()*100,cost=u[:,2].mean()*1.e4,
                    alpha=25200.*(g.mean()-(np.cov(g,r)[0,1]/np.var(r,ddof=1))*r.mean()))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as q:res=pd.DataFrame(q.map(sim,tests))
    log(k,phase,len(res),'elapsed',round(time.perf_counter()-start,1))
    print(res.nlargest(3,'sr').round(3).to_string(index=False),flush=True)
    write(res,VIZ/f'scan3_{k}_{phase}.csv.gz')
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',nargs='+');p.add_argument('--wide',action='store_true')
    args=p.parse_args()
    for ph in args.phase:
        frames=[]
        for k in POOLS:
            frames.append(run(k,ph,args.wide));gc.collect()
        df=pd.concat(frames,ignore_index=True)
        write(df,OUT/f'scan3_{ph}.csv.gz')
        if ph=='year':comp(df)
