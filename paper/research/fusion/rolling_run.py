"""Earlier strict price panel, 2024 through Dec 2026, one continuous portfolio, no tuning.
Archived merger coverage is limited before July 2025. Report frozen positions explicitly.
"""
from standalone import *
from high_policy import expanded
from persistence import recipes,make_center,spike,persistent
def annual_pieces(p):
    for ph in ('24a','24b','val','year','ext'):
        d=dayset(p,ph);b=Book(p,d,anchors=False)
        pp=get_panel(p.key,d,False,5)
        c=context(p,b)
        u=prefix(np.log1p(p.t['ret'].clip(-.3,.3)))
        c['rawlag']=b.z(u[d-4]-u[d-24],3.)
        yield ph,b,pp,c
def getnet(phase,src,sd,opening):
    ph='year' if phase in ['ext','year'] else phase
    pt=gatefile(ph,src,'full',sd,4)
    meta=json.loads(pt.with_suffix('.json').read_text())[-1]
    assert meta['max_exit']<str(opening),(src,ph,opening,meta['max_exit'])
    n=net_for(ph,src,sd,'main')
    assert statehash(n)==meta['hash']
    return n,meta
def start(k):
    p=Pool(k)
    parts=list(annual_pieces(p));days=np.concatenate([v[1].days for v in parts])
    b=Book(p,days,anchors=False);g=conditions(b);pm=b.param(1.,12.)
    periods={'from24':slice(None),'early':slice(0,sum(t[1].n for t in parts[:3]))}
    q0=0
    for ph,bb,_,_ in parts:
        periods[ph]=slice(q0,q0+bb.n)
        q0+=bb.n
    periods['late']=slice(periods['year'].start,None)
    periods['from25']=slice(periods['val'].start,None)
    periods['calendar24']=slice(0,periods['val'].start)
    assert np.all(np.diff(days)==1)
    rows=[];nets={'date':p.d[days+1],'market':b.market,'gate':g['gate']};audit=[]
    ti=time.perf_counter()
    def record(di,sd,nm,z,rule):
        if rule=='flat':x,par=z,pm
        elif rule=='higher':x,par=expanded(b,g,z,rule)
        elif rule=='native_eq':x,par=z,b.param(1.,0.,curv=1.,eta=0.,gamma=0.,fee_scale=0.)
        elif rule=='index':x,par=None,None
        else:x,par=allocation(b,z,g,rule)
        if rule=='index':a=np.zeros((b.n,6));a[:,0]=b.market
        else:a=b.fast(x,par)
        tag=f'{di}__{sd}__{nm}__{rule}'
        nets[tag]=a[:,0].copy()
        if (nm=='main' and rule in ['flat','switch']) or (sd==0 and rule in ['switch','native_eq']):
            df,weights=b.exact(x,par,detail=True)
            diff=np.max(abs(a-df[['net','turnover','cost','cash','exposure','sell']].to_numpy()))
            assert diff<1e-7 and df.kkt.max()<1.e-9
            frozen=[]
            for j,i in enumerate(days):
                hidden=(~p.t['live'][i+1])&(~p.t['member'][i+1])
                frozen.append(weights[j,hidden].sum())
            for horizon in ('early','late','from24'):
                sl=periods[horizon]
                audit.append(dict(pool=k,direction=di,seed=sd,model=nm,policy=rule,period=horizon,days=len(frozen[sl]),err=diff,kkt=df.kkt.max(),
                      max_stale=max(frozen[sl]),last_stale=frozen[sl][-1],avg_stale=np.mean(frozen[sl])))
        for span,sl in periods.items():
            rows.append(dict(pool=k,direction=di,seed=sd,model=nm,policy=rule,period=span,days=len(a[sl]),**metrics(a[sl],b.market[sl])))
    record('fixed_'+k,0,'index',None,'index')
    record('fixed_'+k,0,'EW',np.zeros(b.shape),'native_eq')
    for nm in ['rawlag','raw20','zero','nothing','uniform','fixed_energy']:
        a=[]
        for ph,bb,pp,c in parts:
            if nm in ['uniform','fixed_energy']:
                net,_=getnet(ph,k,17,pp.days[0])
                sig=energy_score(router_state(pp,bb,net),nm)
            elif nm=='nothing':
                a.append(np.zeros(bb.shape));continue
            else:sig=c[nm]
            a.append(compose(bb,sig,c))
        for pol in ['flat','switch']:record('fixed_'+k,0,nm,np.concatenate(a),pol)
    for di in DIRS:
        if di[-1]!=k:continue
        src=di.split('_')[0]
        for sd in SEEDS:
            vals=[]
            for ph,bb,pp,c in parts:
                net,meta=getnet(ph,src,sd,pp.days[0])
                u=energy_score(router_state(pp,bb,net))
                vals.append(compose(bb,u,c))
            z=np.concatenate(vals)
            assert hashcheck(z[periods['late']],di,sd)
            for policy in ['flat','switch','higher','onlybeta','off']:record(di,sd,'main',z,policy)
        log('extended start',di,round(time.perf_counter()-ti,1))
    save(VIZ/f'from24_{k}.npz',**nets)
    write(audit,VIZ/f'from24_check_{k}.csv.gz');write(rows,VIZ/f'from24_results_{k}.csv.gz')
def merge():
    for tag in ['results','check']:
        t=pd.concat([pd.read_csv(VIZ/f'from24_{tag}_{k}.csv.gz') for k in POOLS],ignore_index=True)
        write(t,OUT/f'from24_{tag}.csv.gz')
        if tag=='check':print('max stale',t.groupby(['period','pool']).max_stale.max().unstack().round(5).to_string());continue
        a=t[t.period.isin(['early','from24','late'])&((t.model.isin(['index','EW']))|((t.model=='main')&t.policy.isin(['flat','switch'])))]
        print(a.groupby(['model','policy','period','pool'])[['ar','sr','mdd']].mean().unstack().round(3).to_string())
if __name__=='__main__':
    check();check_gate()
    for k in POOLS:
        if not (VIZ/f'from24_results_{k}.csv.gz').exists():start(k);gc.collect();torch.cuda.empty_cache()
    merge()
