"""Preserve the original optimizer without changing risk target, amplitude or fees."""
from standalone import *
from strict_control import *
def stock_only(ps,src,sd,var='main'):
    if var in ('rawlag','zero'):return np.concatenate([c[var] for a,pp,c in ps])
    net=frozen_gate(src,sd or 17)
    return np.concatenate([energy_score(router_state(pp,a,net),var) for a,pp,c in ps])
def panel_context(ps):
    return {k:np.concatenate([c[k] for a,pp,c in ps]) for k in ps[0][2]}
def one(k):
    b,ps=prep(k);n=ps[0][0].n;c=panel_context(ps);pm=b.param();res=[]
    def eval_one(di,sd,var):
        s=stock_only(ps,di.split('_')[0],sd,var)
        if var=='main':
            assert hashcheck(compose(b,s,c),di,sd)
        for name,x in rule_list(b,c,s).items():
            y=b.fast(x,pm)
            err=np.nan
            if name in ('tier','gap','active') and var=='main':
                df=b.exact(x,pm)
                err=np.max(abs(y[:,0]-df.net))
                assert err<1.e-7,err
                y[:,0]=df.net
            for ph,sl in periods_for(n).items():
                res.append(dict(pool=k,direction=di,seed=sd,variant=var,phase=ph,policy=name,error=err,**metrics(y[sl],b.market[sl])))
    for di in DIRS:
        if di[-1]!=k:continue
        for sd in SEEDS:eval_one(di,sd,'main')
        log('strict',di)
    for v in ['fixed_energy','uniform','rawlag','zero']:eval_one(k+'_'+k,0,v)
    return res
def summary():
    d=pd.read_csv(OUT/'strict_accounts.csv.gz')
    co=['direction','phase','policy']
    q=d[d.variant=='main'].groupby(co,as_index=False)[['ar','sr','mdd','total','beta']].mean()
    u=pd.read_csv(OUT/'strict_refs.csv.gz')
    e=pd.read_csv(OUT/'final_refs.csv.gz');e=e[e.policy=='original'].drop(columns='policy')
    rows=[]
    for r in [u,e]:
        for ref in ['all49','text33']:
            w=q.merge(r[r.ref==ref],on=co if r is u else co[:2],suffixes=('','_ref'))
            assert len(w)==len(q)
            w['target']='same' if r is u else 'filed'
            w['delta']=w.ar-w.ar_ref
            w['ds']=w.sr-w.sharpe
            w['win']=(w.delta>0)&(w.ds>0)
            w['strong']=(w.delta>=5)&(w.ds>=.5)
            rows.append(w)
    z=pd.concat(rows);write(z,OUT/'strict_comparison.csv.gz')
    print(z[z.ref=='all49'].groupby(['policy','target','phase']).win.sum().unstack().to_string())
if __name__=='__main__':
    check();check_gate()
    if not (OUT/'strict_accounts.csv.gz').exists():
        q=[]
        for k in POOLS:
            f=VIZ/f'strict_run_{k}.csv.gz'
            if not f.exists():write(one(k),f)
            q+=pd.read_csv(f).to_dict('records')
            gc.collect()
        write(q,OUT/'strict_accounts.csv.gz')
    if (OUT/'strict_refs.csv.gz').exists():summary()
