"""Annual rolling local fits with an independent backcast, no model reselection."""
from history_data import *
from energy import *
from follow import label_rank,inspect_signal
from datetime import datetime,timezone
YRS=list(range(2017,2024));SPECS=['main','no_peer','no_risk','fixed_energy','uniform','rawlag','raw20','risk_only','none','equal_weight','all_widths']
def freeze():
    check_gate()
    t=OUT/'history_lock.json'
    s=json.loads(t.read_text())['utc'] if t.exists() else datetime.now(timezone.utc).isoformat()
    lock('history_lock',dict(utc=s,protocol=sha(ROOT/'history_protocol.md'),gate=sha(OUT/'gate_lock.json'),
         years=YRS,train_days=420,epochs=4,batch=20,lr=.005,seeds=SEEDS,mode='local only',models=SPECS,
         policies=['flat','switch','no_wave_signal','missing5'],code={k:sha(ROOT/k) for k in ['history_data.py','history_fit.py']}))
def panel_long(p,d,cut=None):
    names,x,raw=routes(p,d[0],d[-1]+1,5)
    valid=p.t['valid'][d][:,names].T
    a=NS(key=p.key,days=p.d[d],idx=d,keys=names,x=x,raw=raw,valid=ts(valid),lag=5,ctrl={})
    if cut is not None:
        assert d[-1]+21<=cut
        ct=controls(p,d,names)
        target,mask=labels_for(p,d,names,ct,cut)
        a.y=ts(target);a.mask=ts(mask);a.exit=p.d[cut]
        assert (a.mask.sum(0)>70).all() and torch.isfinite(a.y).all()
    return a
def fixed_inputs(p,d):
    # Same arithmetic as matched.context. Exclude unrelated controls to keep memory bounded.
    t=p.t;valid=t['valid'][d];z=lambda x:standard(x,valid,3.)
    names=np.arange(valid.shape[1]);ctrl=controls(p,d,names)
    val=np.log(t['amount'].clip(1.))
    val=np.where(np.isfinite(val)&t['live']&(t['amount']>1),val,np.nan)
    for i in range(1,len(val)):val[i]=np.where(np.isfinite(val[i]),val[i],val[i-1])
    act=z(rolling(np.nan_to_num(val),240)[d])
    a=prefix(np.log1p(t['ret'].clip(-.3,.3)))
    return dict(act=act,response=ctrl['sector'].T,defence=ctrl['negative'].T,rawlag=z(a[d-4]-a[d-24]),raw20=ctrl['raw20'].T)
def weights_at(p,yr,days):
    cut=int(days[0]-1)
    train_days=np.arange(cut-20-420,cut-20)
    assert train_days[0]>=339 and train_days[-1]+21==cut and p.d[cut]<p.d[days[0]]
    receipt=VIZ/f'h_{p.key}_{yr}.json'
    def path(sd):return VIZ/f'h_{p.key}_{yr}_{sd}.npz'
    if receipt.exists():
        rows=json.loads(receipt.read_text())
        assert all(r['contract']==sha(OUT/'history_lock.json') and r['hash']==gate_hash(get_gate(path(r['seed']),'full')) for r in rows)
    else:
        tr=panel_long(p,train_days,cut)
        rows=[]
        for sd in SEEDS:
            torch.manual_seed(sd)
            for model,ep,ls in fit_gate(p.key,{p.key:tr},'full',sd,4,20,.005):pass
            export(model,path(sd))
            assert gate_hash(model)==gate_hash(get_gate(path(sd),'full'))
            rows.append(dict(pool=p.key,year=yr,seed=sd,first=p.d[train_days[0]],last=p.d[train_days[-1]],cut=p.d[cut],
                  signal=p.d[days[0]],trade=p.d[days[0]+1],n=len(train_days),valid=tr.mask.sum().item(),loss=ls,
                  alpha=model.alpha().item(),hash=gate_hash(model),contract=sha(OUT/'history_lock.json')))
        dump(rows,receipt)
        del tr,model
        torch.cuda.empty_cache()
    return rows,[get_gate(path(sd),'full') for sd in SEEDS]
class Slice:
    def __init__(self,p,d):
        self.p=p;self.days=d;self.v=p.t['valid'][d];self.shape=self.v.shape
    def z(self,x,clip=None):return standard(x,self.v,clip)
def year_prediction(p,d,models):
    b=Slice(p,d)
    pp=panel_long(p,d);c=fixed_inputs(p,d)
    def stack(nm,sd,z):
        assert np.isfinite(z).all() and z.shape==b.shape and np.max(abs(z[~b.v]))==0.
        return ((nm,sd),z)
    for j,(sd,net) in enumerate(zip(SEEDS,models)):
        s=router_state(pp,b,net)
        stock=energy_score(s)
        yield stack('main',sd,compose(b,stock,c))
        yield stack('no_peer',sd,b.z(stock+c['defence']+.5*c['act']))
        yield stack('no_risk',sd,stock)
        if j==0:
            for name in ['fixed_energy','uniform']:yield stack(name,0,compose(b,energy_score(s,name),c))
            for name in ['rawlag','raw20']:yield stack(name,0,compose(b,c[name],c))
            yield stack('risk_only',0,compose(b,np.zeros(b.shape),c))
            yield stack('none',0,np.zeros(b.shape))
            yield stack('all_widths',0,compose(b,fixed(pp,b)['uniform'],c))
        del s
def history_scores(p):
    all_days=p.dates()
    active=np.flatnonzero(p.t['valid'][all_days].any(0))
    t=time.perf_counter();values={};receipts=[]
    for yr in YRS:
        d=p.dates(yr,yr)
        records,models=weights_at(p,yr,d)
        receipts.extend(records)
        for key,z in year_prediction(p,d,models):
            if key not in values:values[key]=np.zeros((len(all_days),len(active)),'f8')
            values[key][d-all_days[0]]=z[:,active]
        del models
        log('history',p.key,yr,'trained',len(records),'secs',round(time.perf_counter()-t,1))
        gc.collect();torch.cuda.empty_cache()
    assert len(receipts)==21
    return values,active,receipts
def accounts(p,values,active):
    d=p.dates();b=HistoryBook(p,d)
    g=conditions(b)
    # Use exactly the enrolled availability mask. Book data and order restrictions update only at execution.
    years=p.d[d+1].astype('datetime64[Y]').astype(int)+1970
    assert set(years)==set(YRS)
    label={h:label_rank(p,d,b,h) for h in (5,20)}
    curves=dict(dates=p.d[d+1],gate=g['gate'],market=b.market,level=g['level'])
    rows=[];rank=[]
    def evaluate(nm,sd,pol,path,z=None):
        assert np.isfinite(path).all() and (path[:,0]>-1.).all()
        tag=dict(pool=p.key,model=nm,seed=sd,policy=pol)
        for year in YRS+[0]:
            use=years==year if year else np.ones(len(years),bool)
            m=metrics(path[use],b.market[use])
            a=dict(**tag,year=year,days=use.sum(),**m,enabled=g['gate'][use].mean(),changes=abs(np.diff(g['gate'],prepend=g['gate'][0]))[use].sum())
            rows.append(a)
        if pol in ['flat','switch','native','missing5']:
            curves[f'{nm}__{sd}__{pol}']=path[:,0].copy()
        if z is not None and nm in ['main','uniform','rawlag','fixed_energy'] and pol in ['flat','switch']:
            rank.append(dict(**tag,**inspect_signal(z,label)))
    z0=np.zeros(b.shape)
    eq=b.fast(z0,b.param(1.,0.,curv=1.,eta=0.,gamma=0.,fee_scale=0.))
    evaluate('equal_weight',0,'native',eq)
    a=np.zeros_like(eq);a[:,0]=b.market;evaluate('index',0,'native',a)
    for (nm,sd),zz in values.items():
        z=np.zeros(b.shape);z[:,active]=zz
        for pol in ['flat','switch','no_wave_signal']:
            if pol=='flat':s,pm=z,b.param(1.,12.)
            elif pol=='switch':s,pm=allocation(b,z,g)
            else:s,pm=allocation(b,z,g,'off')
            path=b.fast(s,pm)
            evaluate(nm,sd,pol,path,s)
            if pol=='switch' and nm in ['main','fixed_energy','rawlag','none','uniform']:
                evaluate(nm,sd,'missing5',b.missing_cost(s,pm))
            if pol=='flat' and nm=='main':
                evaluate(nm,sd,'flat_missing5',b.missing_cost(s,pm))
    # One penalty on first missing quote; liquidation on next eligible instruction under the scenario.
    evaluate('equal_weight',0,'missing5',b.missing_cost(z0,b.param(1.,0.,curv=1.,eta=0.,gamma=0.,fee_scale=0.)))
    save(VIZ/f'history_{p.key}.npz',**curves)
    write(rank,VIZ/f'history_rank_{p.key}.csv');write(rows,VIZ/f'history_res_{p.key}.csv.gz')
    log('finalized historical accounts',p.key,len(rows))
def run(k):
    tic=time.perf_counter()
    p=Historical(k)
    log('historical data verified',k,p.checks[0]['checked'],round(time.perf_counter()-tic,1))
    write(p.cover,VIZ/f'history_cover_{k}.csv');write(p.checks,VIZ/f'history_checks_{k}.csv')
    values,keys,models=history_scores(p)
    write(models,VIZ/f'history_models_{k}.csv')
    gc.collect();torch.cuda.empty_cache()
    accounts(p,values,keys)
def merge():
    for nm in ['res','cover','checks','rank','models']:
        tab=pd.concat([pd.read_csv(VIZ/('history_'+nm+'_'+k+('.csv.gz' if nm=='res' else '.csv'))) for k in POOLS],ignore_index=True)
        dest=OUT/('history_'+nm+('.csv.gz' if nm=='res' else '.csv'))
        write(tab,dest)
        if nm=='res':
            v=tab[(tab.year==0)&tab.model.isin(['main','fixed_energy','rawlag','uniform','index','equal_weight','none','no_peer'])]
            sub=v[v.policy.isin(['flat','switch','native','missing5','no_wave_signal'])]
            sub=sub[(sub.model=='main')|sub.policy.isin(['switch','native'])]
            print(sub.groupby(['model','policy','pool'])[['ar','sr','mdd']].mean().unstack().round(3).to_string())
if __name__=='__main__':
    freeze()
    for k in sys.argv[1:] or POOLS:
        if not (VIZ/f'history_res_{k}.csv.gz').exists():run(k);gc.collect();torch.cuda.empty_cache()
    if all((VIZ/f'history_res_{k}.csv.gz').exists() for k in POOLS):merge()
