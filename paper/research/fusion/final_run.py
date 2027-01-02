"""Sequential annual and carry-over evaluation of the locked score. First year is computed independently."""
from freeze_main import *
from robust import *
from score import prediction,process_preds,direct
import argparse
def pair(k):
    year=matched_matrix('year',k)
    p=year[0].p
    d=dates(p,'ext')
    # Avoid passing any precomputed baseline forecasts into the extension.
    other=Book(p,d,anchors=False)
    hv=get_panel(k,d,False,lag=5)
    c=context(p,other)
    x=prefix(np.log1p(p.t['ret'].clip(-.3,.3)))
    i=d+1-5
    c['rawlag']=other.z(x[i]-x[i-20],3.)
    second=(other,hv,c)
    assert np.all(np.r_[year[0].days,d]==dates(p,'full'))
    return Book(p,'full',anchors=False),[year,second]
def mainpath(panels,source,sd):
    n=frozen_gate(source,sd)
    return np.concatenate([compose(b,energy_score(router_state(q,b,n)),c) for b,q,c in panels])
def check_year(df):
    prev=pd.read_csv(OUT/'energy.csv.gz')
    prev=prev[(prev.model=='main')&(prev.phase=='year')&(prev.lag==5)&(prev.control=='mix')]
    year=df[(df.phase=='year')&df.policy.isin(prev.rule.unique())]
    q=year.merge(prev,left_on=['direction','seed','policy'],right_on=['direction','seed','rule'],suffixes=('','_prev'),validate='1:1')
    assert len(q)==len(year)
    s=max(abs(q[x]-q[x+'_prev']).max() for x in ['ar','sr','mdd','beta','total','to'])
    assert s<1.e-5,s
    return s
def one_k(k,panels,b):
    ti=time.perf_counter();n=panels[0][0].n
    pars=new_params(b)
    logs=[];allstress=[];curves={};audit=[];ledgers=[];positions=[]
    daily_fields='origin date net gross benchmark_tr cost tax turnover cash held max_weight exposure carry buy sell err'.split()
    for di in DIRS:
        if di[-1]!=k:continue
        src=di.split('_')[0]
        for sd in SEEDS:
            z=mainpath(panels,src,sd)
            assert z.shape==b.shape and np.isfinite(z).all()
            assert np.max(abs(z[~b.v]))==0.
            assert np.max(abs((z*z).sum(1)/b.v.sum(1)-1.))<1e-8
            tag=di+'_'+str(sd)
            for policy,pm in pars.items():
                path=b.fast(z,pm)
                # Run the original Account and quadratic optimizer for every account.
                if policy=='flat':df,hold=b.exact(z,pm,detail=True)
                else:df=b.exact(z,pm)
                ex=df[['net','turnover','cost','cash','exposure','sell']].to_numpy()
                maxdiff=float(abs(ex-path).max())
                assert maxdiff<1.e-7,(k,policy,maxdiff)
                assert df.kkt.max()<1e-9 and (df.origin<df.date).all()
                curves[tag+'_'+policy]=ex[:,0].copy()
                audit.append(dict(pool=k,direction=di,seed=sd,policy=policy,days=len(ex),maxdiff=maxdiff,
                    neterr=abs(path[:,0]-ex[:,0]).max(),kkt=df.kkt.max(),balance=df.err.max(),mincash=df.cash.min(),maxcash=df.cash.max(),
                    maxweight=df.max_weight.max(),n_orders_halt=df.halt_orders.sum(),n_up=df.blocked_upper.sum(),n_down=df.blocked_lower.sum(),
                    asset_check=abs((df.after/df.before-1)-df.net).max(),score_hash=hashlib.sha256(z.tobytes()).hexdigest()))
                for phase,sl in periods_for(n).items():
                    orig=stats(df.iloc[sl])
                    a=metrics(ex[sl],b.market[sl])
                    assert max(abs(orig['sharpe' if x=='sr' else x]-a[x]) for x in ['ar','sr','mdd','beta','total','to','alpha'])<1.e-6
                    logs.append(dict(pool=k,direction=di,seed=sd,policy=policy,phase=phase,model='main',**a,days=orig['days'],
                        first=df.iloc[sl].date.iloc[0],last=df.iloc[sl].date.iloc[-1],gross=orig['gross_ar'],index=orig['idx_ar'],
                        held=orig['held'],excess=orig['excess'],ir=orig['ir'],commission=orig['fees_bp'],tax=orig['tax_bp'],slip=orig['slip_bp'],
                        maxwt=df.iloc[sl].max_weight.max()*100,target=df.iloc[sl].target_beta.mean(),planned=df.iloc[sl].exposure.mean()))
                if policy=='flat':
                    for name,result in stress_year(b,z,pm,n,ex):
                        allstress.append(dict(direction=di,seed=sd,scenario=name,**result))
                    lt=df[daily_fields].copy()
                    lt.insert(0,'seed',sd);lt.insert(0,'direction',di)
                    lt['nav']=df.after/df.before.iloc[0];lt['turnover']=df.turnover
                    latter=(hold**2).sum(-1)
                    top=np.sort(hold,axis=1)[:,-10:].sum(-1)
                    lt['top10']=top;lt['effective_n']=(1.-df.cash)**2/latter
                    ledgers.append(lt)
                    for phase,sl in periods_for(n).items():
                        holdings=hold[sl]
                        vv=df.iloc[sl]
                        mean=holdings.mean(0);w=mean.argmax()
                        positions.append(dict(direction=di,seed=sd,phase=phase,dayavg=vv.held.mean(),max_pct=vv.max_weight.max()*100,
                            effective=lt.iloc[sl].effective_n.mean(),top10=np.mean(top[sl])*100,name=b.p.t['symbol'][w],largest=mean[w]*100))
                    save(VIZ/f'hold_{tag}.npz',w=hold.astype('f4'),date=df.date.to_numpy(dtype=str),symbol=b.p.t['symbol'])
                    del hold
            log(k,di,sd,round(time.perf_counter()-ti,1))
    df=pd.DataFrame(logs)
    err=check_year(df)
    log('independent prefix',k,err)
    write(df,VIZ/f'live_{k}_metrics.csv.gz');write(allstress,VIZ/f'live_{k}_stress.csv.gz')
    write(positions,VIZ/f'live_{k}_positions.csv')
    write(pd.concat(ledgers,ignore_index=True),VIZ/f'live_{k}_daily.csv.gz')
    write(audit,VIZ/f'live_{k}_audit.csv')
    save(VIZ/f'live_{k}.npz',dates=b.p.d[b.days+1],market=b.market,year=np.array(n),**curves)
    print(df[df.policy=='flat'].pivot_table(index='direction',columns='phase',values=['ar','total','sr','mdd','beta']).round(3).to_string(),flush=True)
    dump(dict(primary=sha(OUT/'primary_lock.json'),code=sha(Path(__file__)),annual_err=err),VIZ/f'live_{k}.json')
def run_main():
    assert_frozen();check()
    for k in POOLS:
        lock=VIZ/f'live_{k}.json'
        if lock.exists():
            obj=json.loads(lock.read_text())
            assert obj['primary']==sha(OUT/'primary_lock.json') and obj['code']==sha(Path(__file__))
            continue
        b,ps=pair(k)
        one_k(k,ps,b)
        del b,ps;gc.collect()
    def combine(s):return pd.concat([pd.read_csv(VIZ/f'live_{k}_{s}') for k in POOLS],ignore_index=True)
    test=combine('metrics.csv.gz');rep=combine('audit.csv')
    assert len(test)==11*3*5*3 and len(rep)==11*3*5
    assert len(combine('stress.csv.gz'))==11*3*len(SCENARIOS)
    yrs=check_year(test);print('account checks',rep.days.sum(),rep.maxdiff.max(),yrs)
    for path in ['metrics.csv.gz','stress.csv.gz','positions.csv','daily.csv.gz','audit.csv']:
        write(combine(path),OUT/('primary_'+path))
    log('primary saved')
if __name__=='__main__':run_main()
