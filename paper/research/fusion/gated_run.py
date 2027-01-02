"""Continuous single-seed portfolios. Original Account, matched controls, perturbations and date checks."""
from standalone import *
from follow import label_rank,inspect_signal,process_preds,direct,prediction
from collections import defaultdict
FIXED=['fixed_energy','uniform','rawlag','raw20','raw','prior','zero','nothing','fixed','equal_d','pure_20','beta240','lowrisk','activity','peer_down','no_wave_lag','equal_d_no_risk']
CLOSE=['main','energy_only','fixed_age','neural_only','price','no_level_read','no_detail_read','no_beta','no_act','no_peer','no_down','no_attention','instant','fsde_E','no_aux']
def scenarios(b,z,pm,n,base):
    # Perturb the whole order date, both signal and exposure. Rebuild the exposure and eligible set today.
    lag=np.zeros_like(z);lag[1:]=z[:-1]
    older=pm.copy();older[1:]=pm[:-1]
    for days in [1,5]:
        q=np.zeros_like(z);q[days:]=z[:-days]
        u=pm.copy();u[days:]=pm[:-days]
        yield 'delay'+str(days),days,b.fast(b.z(q),u,start=days)
    for h in [10,20,40,60]:
        yield 'start'+str(h),h,b.fast(z,pm,start=h)
    for fee in [25,30]:
        yield 'fee'+str(fee),0,b.fast(z,pm,fee=fee*.0001)
    yield 'reset',n,b.fast(z,pm,start=n)
    yield 'standard',0,base
def control_scores(b,panels):
    for nm in FIXED:
        scores=[]
        for a,pp,c in panels:
            if nm in ['fixed_energy','uniform']:
                s=router_state(pp,a,frozen_gate(b.k,17))
                z=compose(a,energy_score(s,nm),c)
            elif nm=='nothing':z=np.zeros_like(a.beta)
            elif nm=='equal_d':z=compose(a,fixed(pp,a)['uniform'],c)
            elif nm=='equal_d_no_risk':z=fixed(pp,a)['uniform']
            elif nm=='pure_20':z=c['rawlag']
            elif nm=='lowrisk':z=-c['beta240']
            elif nm=='beta240':z=c['beta240']
            elif nm=='activity':z=c['act']
            elif nm=='peer_down':z=c['response']
            elif nm=='no_wave_lag':z=compose(a,a.z(c['rawlag']+c['raw60']),c)
            else:z=compose(a,c[nm],c)
            scores.append(z)
        yield nm,np.concatenate(scores)
def neural_scores(ps,src,sd,ext):
    net=frozen_gate(src,sd);paths=defaultdict(list)
    for (b,pp,c),x in zip(ps,ext):
        s=router_state(pp,b,net)
        u=energy_score(s)
        for nm in CLOSE:
            if nm=='main':z=compose(b,u,c)
            elif nm=='price':z=u
            elif nm=='no_beta':z=b.z(u+.5*c['act'])
            elif nm=='no_act':z=b.z(u+c['response'])
            elif nm=='no_peer':z=b.z(u+c['defence']+.5*c['act'])
            elif nm=='no_down':z=b.z(u+c['peer']+.5*c['act'])
            elif nm in ['no_attention','no_aux','instant']:
                f=net_for('year',src,sd,nm)
                z=compose(b,energy_score(router_state(pp,b,f),nm),c)
            elif nm=='fsde_E':
                f=restore(pathof('year',src,'E',sd,4),'E')
                z=direct(process_preds(prediction(f,x,b)[0],b),b)
            else:z=compose(b,energy_score(s,nm),c)
            paths[nm].append(z)
    for nm,v in paths.items():yield nm,np.concatenate(v)
def ruleset(nm,g):
    if nm=='main':return RULES+['cold','slow','style_only','breadth_only','index_only']+[q for q in g if q.startswith('width')]
    if nm in FIXED:return ['switch','off','onlybeta','onlysign','flat']
    return ['switch']
def gatecheck(b,g):
    for n in [1,130,b.n//2,b.n-20]:
        d=np.arange(b.days[0]-120,b.days[n-1]+1)
        x=inputs(b.p,d)[0]
        for key,v in x.items():assert np.max(abs(g[key][:n]-v[120:]))<1.e-8
        assert np.array_equal(g['gate'][:n],decision(x['level'])[120:])
    return pd.DataFrame(dict(pool=b.k,signal=b.p.d[b.days],date=b.p.d[b.days+1],index_return=b.market,**g))
def do_one(k):
    t=time.perf_counter();b,ps=prep(k);n=ps[0][0].n;g=conditions(b);vol=volatility(b)
    tab=gatecheck(b,g);write(tab,VIZ/f'switch_days_{k}.csv.gz')
    label={ph:{h:label_rank(a.p,a.days,a,h) for h in [5,20]} for ph,(a,pp,c) in zip(['year','second'],ps)}
    led={};aud=[];rows=[];stress=[];curves={};q=[]
    ext=[panel(k,ph,False) for ph in ['year','ext']]
    def capture(ident,z,pm):
        df,hold=b.exact(z,pm,detail=True)
        u=df[['net','turnover','cost','cash','exposure','sell']].to_numpy()
        err=abs(u-b.fast(z,pm)).max()
        assert err<1.e-7 and df.kkt.max()<1.e-9 and (df.origin<df.date).all()
        assert abs(df.after/df.before-1.-df.net).max()<1.e-9
        s=ident['direction']+'_'+str(ident['seed'])
        led[s]=np.stack([u[:,0],u[:,1],u[:,2],u[:,3],u[:,4],df.max_weight,df.held,1./(hold**2).sum(1)],axis=1)
        aud.append(dict(**ident,maxerr=err,kkt=df.kkt.max(),balance=df.err.max(),cash=df.cash.min(),maxwt=df.max_weight.max(),
             halt=df.halt_orders.sum(),up=df.blocked_upper.sum(),down=df.blocked_lower.sum(),days=len(df),sha=hashlib.sha256(z.tobytes()).hexdigest()))
        for ph,sl in periods_for(n).items():
            old=stats(df.iloc[sl]);new=metrics(u[sl],b.market[sl])
            assert max(abs(old['sharpe' if key=='sr' else key]-new[key]) for key in ['ar','sr','mdd','total','alpha','beta','to'])<1.e-6
        for scenario,skip,path in scenarios(b,z,pm,n,u):
            for phase,sl in periods_for(n).items():
                if scenario=='reset' and phase!='second':continue
                first=max(skip,sl.start or 0);last=sl.stop or b.n
                stress.append(dict(**ident,scenario=scenario,phase=phase,**metrics(path[first-skip:last-skip],b.market[first:last])))
        return u
    def eval1(di,sd,nm,z,rule):
        ident=dict(pool=k,direction=di,seed=sd,model=nm,policy=rule)
        zz,pm=allocation(b,z,g,rule,vol) if rule!='flat' else (z,b.param(1.,12.))
        if rule=='switch' and nm=='main':a=capture(ident,zz,pm)
        else:a=b.fast(zz,pm)
        out=[]
        for ph,sl in periods_for(n).items():
            value={}
            if rule=='switch' and ph!='full' and nm in ['main','uniform','fixed_energy','rawlag','raw20','zero','price','fsde_E']:
                value=inspect_signal(zz[sl],label[ph])
            out.append(dict(**ident,phase=ph,**metrics(a[sl],b.market[sl]),**value))
        return out,f'{di}__{sd}__{nm}__{rule}',a[:,0].copy()
    def pull(job):
        a,key,path=job.result()
        rows.extend(a)
        if key.endswith('__switch') or '__main__' in key:curves[key]=path
    with ThreadPoolExecutor(max_workers=4) as ex:
        def add(di,sd,nm,z):
            assert np.isfinite(z).all() and z.shape==b.shape and np.max(abs(z[~b.v]))==0
            for rule in ruleset(nm,g):
                if rule=='switch' and nm=='main':
                    assert hashcheck(z,di,sd)
                    value=eval1(di,sd,nm,z,rule)
                    a,key,path=value;rows.extend(a);curves[key]=path
                else:q.append(ex.submit(eval1,di,sd,nm,z,rule))
                if len(q)>9:pull(q.pop(0))
        for nm,z in control_scores(b,ps):add('fixed_'+k,0,nm,z)
        for di in DIRS:
            if di[-1]!=k:continue
            for sd in SEEDS:
                for nm,z in neural_scores(ps,di.split('_')[0],sd,ext):add(di,sd,nm,z)
            log('account',di,round(time.perf_counter()-t,1))
        for task in q:pull(task)
    save(VIZ/f'gpaths_{k}.npz',**curves)
    # Retain lossless paths for net returns. Secondary ledger fields are not used to reconstruct P&L.
    data={'dates':b.p.d[b.days+1],'market':b.market,'gate':g['gate'],'cols':np.array('net turnover cost cash exposure max_weight held effective'.split())}
    for kk,v in led.items():
        data[kk]=v[:,0];data['extra_'+kk]=v[:,1:].astype('f4')
    save(OUT/f'gated_daily_{k}.npz',**data)
    for nm,values in [('metrics',rows),('audit',aud),('stress',stress)]:write(values,VIZ/f'gated_{nm}_{k}.csv.gz')
def merge():
    def read(s):return pd.concat([pd.read_csv(VIZ/f'{s}_{k}.csv.gz') for k in POOLS],ignore_index=True)
    write(read('switch_days'),OUT/'gate_days.csv.gz')
    df=read('gated_metrics')
    write(df,OUT/'gated_metrics.csv.gz');write(read('gated_audit'),OUT/'gated_audit.csv')
    write(read('gated_stress'),OUT/'gated_stress.csv.gz')
    a=df[(df.model=='main')&(df.policy=='switch')].groupby(['direction','phase'])[['ar','sr','mdd','total','beta']].mean()
    assert len(a)==33
    print(a.unstack()[['ar','sr','total']].round(3).to_string())
if __name__=='__main__':
    check();check_gate()
    for k in POOLS:
        if not (VIZ/f'gated_stress_{k}.csv.gz').exists():do_one(k);gc.collect();torch.cuda.empty_cache()
    merge()
