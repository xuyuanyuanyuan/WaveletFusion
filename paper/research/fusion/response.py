"""Market-wide gating of the unchanged cross-sectional wavelet score. Entirely retrospective."""
from regime import *
import argparse
def covariates(b,verify=True):
    q=pd.read_csv(VIZ/'observables.csv.gz')
    t=q[q.pool==b.k].set_index('signal').loc[b.p.d[b.days]]
    assert np.array_equal(t.date.values,b.p.d[b.days+1])
    vals={key:t[key].to_numpy() for key in t if key not in ['pool','date']}
    if verify:
        direct=study_inputs(b.p,b.days)
        assert max(np.max(abs(direct[key]-vals[key])) for key in vals)<1e-8
    return vals

def recent(x,n=10):
    # Past-only normalized exponential smoother, first valid signal as warm start.
    return pd.Series(x).ewm(span=n,adjust=False).mean().to_numpy()
def regime_scores(a):
    b=a['beta_wave'];i=a['index_wave'];m=a['market_wave'];v=a['risk_wave'];f=a['ic5mix'];h=a['ic5']
    t=a['index_slow'];bre=a['breadth'];style=.5*(v+b)
    risk=.5*(m+i)
    sm=risk+.25*style
    agree=np.minimum(risk,(b+v)*.5)
    out=dict(wave=i,basket=m,both=risk,beta=b,style=style,confidence=sm,agree=agree,
        trailing=t,fast=a['index_fast'],ic5=6.*h,ic5mix=6.*f,post=risk+3.*f,
        breadth=(bre-.50)*4.,volatility=1.-a['isvol'],offpeak=1.-a['index_peak']/6.,
        core=risk+.25*style+2.*f,contrast=2.*m-i,
        drift=sm+.35*(bre-.5)*4.,protect=np.minimum(i,.5*(m+b)),
        concentration=risk-np.maximum(0.,i-m),cross=risk-.5*np.maximum(0.,i-m)+.25*style,
        flow=.5*(m+i)+.25*style+3.*(f+h)*.5,
        transition=sm+.25*(a['index_change']+a['market_change']),
        peak=sm-.3*np.maximum(0.,a['index_peak']/5.-1.))
    return out
def band(level,how='smooth',mid=.25):
    if how=='smooth':return .5+.5*np.tanh(2.*(level-mid))
    if how=='linear':return np.clip(.5+level-mid,0.,1.)
    if how=='firm':return np.clip(.5+2.*(level-mid),0.,1.)
    if how=='hold':
        on=float(level[0]>=mid);v=[]
        for q in level:
            if q>mid+.25:on=1.
            if q<mid-.25:on=0.
            v.append(on)
        return np.array(v)
    if how=='binary':return (level>mid).astype(float)
    raise KeyError(how)
def control_inputs(b):
    c=context(b.p,b)
    r=b.p.t['ret'].clip(-.3,.3)
    h=b.days;v=b.v
    c['vol']=b.z(np.log(rolling(r*r,120)[h].clip(1.e-8)),3.)
    x=prefix(np.log1p(r))
    c['rawlag']=b.z(x[h-4]-x[h-24],3.)
    return c
def protection(c,b,s,option,e=None):
    z=b.z
    if option=='off':return np.zeros_like(s)
    if option=='flip':return -s
    if option=='stay':return s
    if option=='reverse':return -c['response']
    if option=='defensive':return -z(c['vol']+c['beta240'])
    if option=='defensive2':return -z(c['vol']+c['response'])
    if option=='volatile':return -c['vol']
    if option=='stable':return -c['beta240']
    if option=='counter':return -z(s+c['vol'])
    if option=='liquid':return z(c['act']-c['vol'])
    if option=='contrarian':return -c['raw20']
    if option=='fsde':return e
    if option=='fusion':return z(e-c['response'])
    raise KeyError(option)
def policy_with_gate(b,g,high=1.,low=0.,scale=12.,gamma=.018):
    return b.param(low+(high-low)*g,scale,gamma=gamma)
def trade_signals(b,z,anchor,g,protect=1.):
    return z*g[:,None]+anchor*(protect*(1.-g))[:,None]
def observed_path(b,z,pm,n,meta):
    a=b.fast(z,pm)
    rec=dict(**meta)
    for name,sl in periods_for(n).items():
        result=metrics(a[sl],b.market[sl])
        for key in ('ar','sr','beta','mdd','to','total'):rec[name+'_'+key]=result[key]
        rec[name+'_goal']=pm[sl,0].mean()
    return rec
def assess_rules(gate_only=False):
    # Grid controls use common transforms of observables; no new configurations for individual markets.
    return [(name,how,t) for name in regime_scores(defaultdict(lambda:np.zeros(1))) for how in ('linear','firm','hold') for t in [0.,.25,.5]]
def screen(k):
    b=Book(Pool(k),'full',anchors=False);n=len(b.p.step('year'));c=control_inputs(b)
    a=covariates(b);r=regime_scores(a)
    with np.load(VIZ/f'price_{k}.npz') as z:stock=np.mean([z[f'stock_{k}_{k}_{sd}'].astype(float) for sd in SEEDS],0)
    score=b.z(stock+c['response']+.5*c['act'])
    # In screening only, average the three local price signals before trading.
    anchors={opt:protection(c,b,score,opt) for opt in ['off','stay','flip','defensive','reverse']}
    jobs=[]
    for name,how,mid in assess_rules():
        gate=band(r[name],how,mid)
        for high in [1.,1.25]:
            pm=policy_with_gate(b,gate,high)
            for anchor in anchors:
                jobs.append((name,how,mid,high,anchor,gate,pm))
    def run(x):
        name,how,mid,high,anchor,g,pm=x
        v=trade_signals(b,score,anchors[anchor],g)
        return observed_path(b,v,pm,n,dict(pool=k,name=name,how=how,mid=mid,high=high,anchor=anchor))
    ti=time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as tp:result=list(tp.map(run,jobs))
    log(k,len(jobs),round(time.perf_counter()-ti,1))
    return pd.DataFrame(result)
def compare(df,cols,return_data=False):
    z=df.pivot(index=cols,columns='pool',values=['year_ar','year_sr','full_ar','full_sr','second_total','second_sr','full_mdd','full_to'])
    table=pd.read_csv(OUT/'references.csv')
    table['pool']=table.direction.str[-1]
    refs=table[table.ref=='all49'].groupby(['phase','pool'])[['ar','sharpe','total']].max()
    for phase in ('full','year','second'):
        tag='total' if phase=='second' else 'ar';comp=refs.loc[phase,tag]
        a=np.log((100.+z[phase+'_'+tag])/(100.+comp))* (6. if tag=='total' else 4.)
        s=z[phase+'_sr']-refs.loc[phase,'sharpe']
        u=np.minimum(a,s)
        z[phase+'_min']=u.min(1);z[phase+'_avg']=u.mean(1)
        z[phase+'_win']=(u>0).sum(1)
    z['weakest']=np.minimum(z.year_min,z.full_min)
    z['gain']=z.weakest+.30*z.full_avg+.15*z.year_avg+.10*z.second_avg-.01*z.full_to.mean(1)
    grp=z[['year_ar','year_sr','full_ar','full_sr','second_total','second_sr','full_mdd','gain','weakest']]
    if not return_data:
        print('wins vs original all49:',z.groupby(['year_win','full_win']).size().to_string())
        print(grp.loc[z.gain.nlargest(9).index].round(2).to_string())
        print(grp.loc[z.second_min.nlargest(3).index].round(2).to_string())
    return z
def run():
    t=[]
    for k in POOLS:
        path=VIZ/f'regime_grid_{k}.csv.gz'
        if not path.exists():write(screen(k),path)
        t.append(pd.read_csv(path));gc.collect()
    df=pd.concat(t,ignore_index=True)
    write(df,VIZ/'regime_grid.csv.gz')
    z=compare(df,['name','how','mid','high','anchor'])
    keys=z[['gain','weakest','full_avg','year_avg','second_avg','year_win','full_win','second_win']]
    keys.columns=keys.columns.get_level_values(0)
    write(keys.reset_index().sort_values('gain',ascending=False),OUT/'response_search.csv.gz')
if __name__=='__main__':run()
