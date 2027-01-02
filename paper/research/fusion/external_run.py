"""New universe, identical locked weights and identical delayed feedback. No optimization."""
from update_model import *
from external_data import *
def freeze_test():
    freeze_update()
    t=OUT/'external_lock.json'
    stamp=json.loads(t.read_text())['utc'] if t.exists() else datetime.now(timezone.utc).isoformat()
    lock('external_lock',dict(utc=stamp,spec=selected(),fixed=sha(OUT/'update_lock_v2.json'),source='AB',seeds=SEEDS,
        code={k:sha(ROOT/k) for k in ['external_data.py','external_run.py','external.md']},note='Prior diagnostics only. Universe and date fixed. No feedback from D used to select any strategy.'))
def context_new(p,b):
    d=b.days;ctrl=controls(p,d,np.arange(b.shape[1]))
    z=lambda x:b.z(x,3.)
    t=p.t
    val=np.log(t['amount'].clip(1.))
    val=np.where(np.isfinite(val)&t['live']&(t['amount']>1),val,np.nan)
    for j in range(1,len(val)):val[j]=np.where(np.isfinite(val[j]),val[j],val[j-1])
    act=z(rolling(np.nan_to_num(val),240)[d])
    a=prefix(np.log1p(t['ret'].clip(-.3,.3)))
    return dict(act=act,defence=ctrl['negative'].T,long_down=ctrl['slow'].T,peer=ctrl['peer'].T,
            rawlag=z(a[d-4]-a[d-24]),raw20=ctrl['raw20'].T,zero=np.zeros(b.shape))
def external(k):
    s=selected();t0=time.perf_counter()
    if k in ['B','D']:
        p=NewPool(k);b=HistoryBook(p,p.span())
        proof=pd.read_csv(VIZ/f'external_info_{k}.csv').iloc[0]
        assert all(proof[x]==p.audit[x] for x in ['source','price_sha','index_sha','mapping','events','checks'])
        c=context_new(p,b)
    else:
        p=Pool('B')
        with np.load(p.p/'tape.npz') as ix:
            p.t['industry']=ix['industry'];p.t['amount']=ix['amount']
        b=Book(p,np.flatnonzero((p.d>='2025-07-01')&(p.d<='2026-09-02'))-1,anchors=False)
        c=context_new(p,b)
    g=conditions(b);u,_,_=updated_signals(b,s)
    yr=(p.d[b.days+1]<='2026-06-30').sum()
    assert yr==242 and b.n==288
    log('external features',k,b.n,round(time.perf_counter()-t0,1))
    curves=dict(dates=p.d[b.days+1],signal=p.d[b.days],gate=g['gate'],market=b.market,year=yr)
    rows=[];audit=[]
    def capture(name,sd,values,policy='main',test=True):
        if name=='index':
            a=np.zeros((b.n,6));a[:,0]=b.market
        else:
            if name=='EW':z,pm=values,b.param(1.,0.,curv=1.,eta=0.,gamma=0.,fee_scale=0.)
            else:z,pm=allocation(b,values,g)
            a=b.fast(z,pm) if policy=='main' else b.missing_cost(z,pm)
        if policy=='main' and name!='index':curves[f'{name}_{sd}']=a[:,0]
        for ph,sl in periods_for(yr).items():
            rows.append(dict(pool=k,source='AB' if sd else 'none',model=name,seed=sd,period=ph,policy=policy,days=len(a[sl]),
                **metrics(a[sl],b.market[sl])))
        if test and k in ['B','D'] and name in ['main','blend','fixed_energy','rawlag','EW']:
            capture(name,sd,values,'missing5',False)
    capture('index',0,None);capture('EW',0,c['zero'])
    pp=panel_long(p,b.days)
    for sd in SEEDS:
        net=frozen_gate('AB',sd)
        state=router_state(pp,b,net)
        signal=energy_score(state)
        for name,score in [('main',corrected(c,b,signal,u['main'],s)),('no_feedback',corrected(c,b,signal,u['frozen'],s)),
                 ('no_peer',corrected(c,b,signal,u['main'],s,'no_peer')),('blend',blended(b,c,signal)),
                 ('price',corrected(c,b,signal,u['price'],s)),('volume',corrected(c,b,signal,u['volume'],s))]:
            capture(name,sd,score)
        if sd==17:
            for name in ('fixed_energy','uniform','rawlag','raw20','zero'):
                a=energy_score(state,name) if name in ('fixed_energy','uniform') else c[name]
                capture(name,0,blended(b,c,a,name))
                capture('withIF_'+name,0,corrected(c,b,a,u['main'],s))
            capture('background',0,blended(b,c,c['zero'],'background'))
        log('external',k,sd,round(time.perf_counter()-t0,1))
    save(VIZ/f'newpool_{k}.npz',**curves)
    write(rows,VIZ/f'newpool_{k}.csv.gz')
def merge():
    d=pd.concat([pd.read_csv(VIZ/f'newpool_{k}.csv.gz') for k in ('B','B_ref','D')])
    with np.load(VIZ/'newpool_B.npz') as approx,np.load(VIZ/'newpool_B_ref.npz') as ref:
        assert np.array_equal(approx['dates'],ref['dates'])
        diag=[]
        for name in approx.files:
            if name in ['dates','signal','year']:continue
            a=approx[name];r=ref[name]
            diag.append(dict(model=name,rho=np.corrcoef(a,r)[0,1],diff=abs(a-r).mean(),year_corr=np.corrcoef(a[:242],r[:242])[0,1]))
        write(diag,OUT/'newpool_match.csv')
    write(d,OUT/'newpool_res.csv.gz')
    write(pd.concat([pd.read_csv(VIZ/f'external_info_{k}.csv') for k in ['B','D']]),OUT/'newpool_info.csv')
    print(d[(d.policy=='main')&(d.period=='year')].groupby(['model','pool'])[['ar','sr']].mean().unstack().round(3).to_string())
if __name__=='__main__':
    freeze_test()
    for k in ['B_ref','B','D']:
        if not (VIZ/f'newpool_{k}.csv.gz').exists():external(k);gc.collect();torch.cuda.empty_cache()
    merge()
