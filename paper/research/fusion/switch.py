"""Test two interpretable market signals and independent defensive readings. Exploratory post-extension."""
from response import *
def state_signal(o,key='breadth_beta',extrapolate=1.):
    r=regime_scores(o)
    ew=r['basket'];idx=r['wave']
    balanced=ew-extrapolate*(idx-ew).clip(0.)
    compare=ew-extrapolate*(idx-ew)
    level={'breadth_beta':np.minimum(balanced,r['beta']),'market':balanced,'beta':r['beta'],
        'consensus':np.minimum(balanced,r['style']),'contrast':compare,'comparison':np.minimum(compare,r['beta']),
        'mix':np.minimum(balanced,.5*r['beta']+r['ic5mix']*.5),
        'confirm':np.minimum(balanced,(2*r['beta']+r['ic5mix'])/3.),
        'slow':np.minimum(balanced,o['beta_slow']),
        'normal':np.minimum(balanced,o['recent_wave']),
        'no_wave':np.minimum(o['market_slow']-(o['index_slow']-o['market_slow']).clip(0.)*extrapolate,o['beta_slow'])}
    return level[key]
def transfer(v,h=.25,mid=0.,warm=None):
    if h<0:return np.clip(.5+(v-mid)/(-2*h),0.,1.)
    on=float(v[0]>=mid) if warm is None else warm
    g=[]
    for a in v:
        if a>mid+h:on=1.
        if a<mid-h:on=0.
        g.append(on)
    return np.array(g)
def state(o,kind='breadth_beta',h=.25,mid=0.,e=1.):
    return transfer(state_signal(o,kind,e),h,mid)
def plan():
    for kind in ['breadth_beta','comparison','market','contrast','beta','consensus','mix','confirm','slow','normal','no_wave']:
        for h in [.25,.35,.15,-.25]:
            for hi in [1.,1.25]:
                for anchor in ['off','stay','flip','defensive','fsde','fusion','volatile','stable','reverse','counter']:
                    yield dict(kind=kind,h=h,hi=hi,anchor=anchor)
def baseline_info(k,phase='full'):
    b=Book(Pool(k),phase,anchors=False)
    c=control_inputs(b)
    o=covariates(b)
    if phase=='full':
        with np.load(VIZ/f'price_{k}.npz') as v:stock=np.mean([v[f'stock_{k}_{k}_{sd}'].astype(float) for sd in SEEDS],0)
        with np.load(VIZ/f'heads_{k}.npz') as v:fsde=np.mean([v[f'E_{k}_{k}_{sd}'].astype(float) for sd in SEEDS],0)
    else:
        with np.load(VIZ/f'early_scores_{k}_{phase}.npz') as u:stock=u['stock'];fsde=u['fsde']
    return b,c,o,b.z(stock+c['response']+.5*c['act']),b.z(fsde)
def explore(k):
    b,c,o,z,e=baseline_info(k)
    n=len(b.p.step('year'));jobs=list(plan())
    opts={nm:protection(c,b,z,nm,e) for nm in set(j['anchor'] for j in jobs)}
    gates={(kind,h):state(o,kind,h) for kind,h in set((j['kind'],j['h']) for j in jobs)}
    def run(cf):
        g=gates[cf['kind'],cf['h']]
        v=trade_signals(b,z,opts[cf['anchor']],g)
        pm=policy_with_gate(b,g,cf['hi'])
        return observed_path(b,v,pm,n,dict(pool=k,switches=int(abs(np.diff(g)).sum()),**cf))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as tp:rows=list(tp.map(run,jobs))
    log(k,len(rows),round(time.perf_counter()-start,2))
    return pd.DataFrame(rows)
def metric_table(df,cols):
    z=compare(df,cols,True)
    matched=pd.read_csv(OUT/'final_refs.csv.gz');r=matched[(matched.policy=='flat')&(matched.ref=='all49')]
    m=r.groupby(['phase',r.direction.str[-1]])[['ar','sharpe','total']].max()
    for phase in ['year','second','full']:
        col='total' if phase=='second' else 'ar'
        a=z[phase+'_'+col]-m.loc[phase,col]
        s=z[phase+'_sr']-m.loc[phase,'sharpe']
        z[phase+'_vs']=(np.minimum(a*.02,s)).min(axis=1)
        z[phase+'_matched']=((a>0)&(s>0)).sum(axis=1)
    return z
def run():
    full=[]
    for k in POOLS:
        f=VIZ/f'switch_{k}.csv.gz'
        if not f.exists():write(explore(k),f)
        full.append(pd.read_csv(f));gc.collect()
    df=pd.concat(full,ignore_index=True)
    write(df,VIZ/'switch.csv.gz')
    z=metric_table(df,['kind','h','hi','anchor'])
    print('both horizons vs published',len(z[(z.year_win==3)&(z.full_win==3)]),'and supplement',len(z[(z.year_win==3)&(z.full_win==3)&(z.second_win==3)]))
    cols=['year_ar','year_sr','full_ar','full_sr','second_total','second_sr','full_mdd']
    print(z.loc[('breadth_beta',.25,1.),cols].round(2).to_string())
    s=z[(z.year_win==3)&(z.full_win==3)]
    print(s.loc[s.second_min.nlargest(6).index,cols].round(2).to_string())
    t=s[(s.full_matched==3)&(s.year_matched==3)]
    print('stronger ref held fixed',len(t))
    print(t.loc[t.second_min.nlargest(8).index,cols].round(2).to_string())
    score=z[['year_win','full_win','second_win','year_matched','full_matched','second_matched','year_min','full_min','second_min','gain']].copy()
    score.columns=score.columns.get_level_values(0)
    write(score.reset_index(),OUT/'switch_search.csv.gz')
if __name__=='__main__':run()
