"""Relative response and causal persistence of concentrated rankings. Original fee, target and order model."""
from feasible import *
import itertools
def recipes(b,c,s):
    z=b.z;y=c['beta60'];x=c['beta240'];q=c['response']
    down=z(c['defence']+c['long_down']);p=c['peer'];t=c['long_down']
    delta=z(x-y)
    core=z(s+q+.5*c['act'])
    mix=z(s+down+delta)
    both=z(s+q+delta)
    co=z(s+z(p+t)+.5*c['act'])
    relative=z(s+q+z(down-y))
    rank=z(c['sector120'])
    return dict(core=core,gap=mix,absolute=both,stale=relative,tier=co,cycle=z(core+rank),flat=z(s+down),
            joint=z(core+delta),long=z(s+q+t+delta),tilt=z(co+delta),resid=z(core+.5*delta),sectors=z(both+.5*rank),
            light=z(s+.5*down+delta),pair=z(s+down+.5*delta),region=z(mix+.5*rank),lag=z(mix+c['rawlag']*.5),
            detail=z(mix+.5*c['detail']),reverse=z(mix-c['raw20']*.5))
def make_center(b,c,s):
    # Same mapping for every stock universe. The original risk objective is unchanged.
    return b.z(s+.7*(b.common[:,None]-1.)*c['beta60'])
def spike(b,v,how):
    if how=='two':
        n=(b.v.sum(1)*.02).astype(int)
        y=np.sort(np.where(b.v,-v,np.inf),axis=1)[np.arange(len(v)),n]
        return b.z((v+y[:,None]).clip(0.))
    if how=='cube':return b.z(v**3)
    if how=='pos4':return b.z(v.clip(0.)**4)
    if how=='fixed':return b.z((v-1.75).clip(0.))
    if how=='focus':
        n=(b.v.sum(1)*.05).astype(int)
        y=np.sort(np.where(b.v,-v,np.inf),axis=1)[np.arange(len(v)),n]
        return b.z((v+y[:,None]).clip(0.)**.5)
    return reshape(b,v,how)
def persistent(b,x,span):
    # Standard EWMA, initialize at first observed value, retired constituents are masked.
    if span<=1:return x
    q=2./(1.+span)
    u=lfilter([q],[1.,q-1.],x,axis=0,zi=(1.-q)*x[:1])[0]
    return b.z(u)
def run(k):
    b,c,s,n=setup(k);pm=b.param();q=[];rows=[]
    r=recipes(b,c,s);ti=time.perf_counter()
    def evaluate(meta,v,h):
        x=persistent(b,v,h)
        return observed_path(b,x,pm,n,dict(pool=k,**meta,span=h))
    with ThreadPoolExecutor(max_workers=5) as ex:
        for nm,adj in itertools.product(r,['zero','align','half']):
            x=r[nm]
            if adj=='align':x=make_center(b,c,x)
            elif adj=='half':x=b.z(x+.35*(b.common[:,None]-1.)*c['beta60'])
            for how in ['top5','two','cube','pos4','fixed','focus','cubic']:
                v=spike(b,x,how)
                for span in [1,5,10,20]:
                    q.append(ex.submit(evaluate,dict(signal=nm,adj=adj,how=how),v,span))
                    if len(q)>12:rows.append(q.pop(0).result())
        for a in q:rows.append(a.result())
    log(k,len(rows),round(time.perf_counter()-ti,1))
    return pd.DataFrame(rows)
if __name__=='__main__':
    r=[]
    for k in POOLS:
        f=VIZ/f'strict_s4_{k}.csv.gz'
        if not f.exists():write(run(k),f)
        r.append(pd.read_csv(f));gc.collect()
    q=pd.concat(r,ignore_index=True)
    z=compare(q,['signal','adj','how','span'],True)
    cols=['year_ar','year_sr','full_ar','full_sr','second_total']
    print('all',sum(z.year_win==3),sum((z.year_win==3)&(z.full_win==3)))
    print(z.loc[z.year_min.nlargest(4).index,cols].round(2).to_string())
    print(z.loc[z.gain.nlargest(4).index,cols].round(2).to_string())
    s=z[['year_win','full_win','second_win','year_min','full_min','second_min','gain']].copy()
    s.columns=s.columns.get_level_values(0);write(s.reset_index(),OUT/'strict_persistence.csv.gz')
