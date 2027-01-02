"""Locked energy-plus-router score and single-intervention diagnostics on the earlier windows."""
from dual import *
from scipy.stats import rankdata
from functools import lru_cache
def net_for(phase,src,seed,variant,lag=5):
    mode={'instant':'instant','no_attention':'local','no_aux':'noaux','level_only':'trend','detail_only':'detail',
          'global_fit':'static','static_only':'static','random':'random','zero_net':'uniform'}.get(variant,'full')
    return gate_by_kind(phase,src,seed,mode,lag)
@torch.no_grad()
def router_state(pp,b,net):
    g=components(net,pp,b)
    diff=g.raw-g.prior
    x=pp.x[:,MEM-1:];en=pp.x[...,2]
    a=net.alpha()
    h=smooth96(en,a)
    return NS(pp=pp,b=b,net=net,a=a,x=x,e=en,h=h,diff=diff,full=g.raw,prior=g.prior)
@torch.no_grad()
def energy_score(s,variant='main',return_meta=False):
    pp=s.pp;b=s.b;en=s.e;h=s.h;diff=s.diff
    # Interventions are applied to both branches before pooling, not to the final list of stocks.
    level_weight=2.*h+.5*diff[:,:,0]
    detail_weight=2.*h+.5*diff[:,:,1]
    if variant in ['main','random','no_attention','no_aux']:pass
    elif variant=='static_only':
        level_weight,detail_weight=s.full.unbind(2)
    elif variant=='global_fit':
        e=smooth96(en,en.new_tensor(.75))
        level_weight=2.*e+.5*s.full[:,:,0];detail_weight=2.*e+.5*s.full[:,:,1]
    elif variant=='with_bias':
        level_weight=2.*h+.5*s.full[:,:,0];detail_weight=2.*h+.5*s.full[:,:,1]
    elif variant=='single_layer':
        level_weight=2.*h+s.diff[:,:,0];detail_weight=2.*h+s.diff[:,:,1]
    elif variant=='energy_only':
        level_weight=detail_weight=2.*h
    elif variant=='fixed_energy':
        level_weight=detail_weight=2.*smooth96(en,en.new_tensor(.75))
    elif variant=='fixed_age':
        e=smooth96(en,en.new_tensor(.75))
        level_weight=2.*e+.5*diff[:,:,0];detail_weight=2.*e+.5*diff[:,:,1]
    elif variant=='flat_kernel':
        e=smooth96(en,en.new_tensor(1.))
        level_weight=2.*e+.5*diff[:,:,0];detail_weight=2.*e+.5*diff[:,:,1]
    elif variant=='neural_only':
        level_weight=.5*diff[:,:,0];detail_weight=.5*diff[:,:,1]
    elif variant=='instant':
        assert s.net.mode=='instant'
        e=en[:,MEM-1:]
        level_weight=2.*e+.5*diff[:,:,0];detail_weight=2.*e+.5*diff[:,:,1]
    elif variant=='energy_now':
        level_weight=detail_weight=2.*en[:,MEM-1:]
    elif variant=='recent':
        e=en.unfold(1,12,1)[:,MEM-12:].mean(-1)
        level_weight=2.*e+.5*diff[:,:,0];detail_weight=2.*e+.5*diff[:,:,1]
    elif variant=='shared':
        w=center(torch.stack([level_weight,detail_weight],2),pp.valid)
        level_weight=w[:,:,0].expand_as(h);detail_weight=w[:,:,1].expand_as(h)
    elif variant=='uniform':
        level_weight=detail_weight=torch.zeros_like(h)
    elif variant=='level_only':
        assert s.net.mode=='trend'
        level_weight=.5*diff[:,:,0];detail_weight=torch.zeros_like(h)
    elif variant=='detail_only':
        assert s.net.mode=='detail'
        level_weight=torch.zeros_like(h)
    elif variant=='no_detail_read':
        # The bank and weights still see detail; only the value head has been removed.
        pass
    elif variant=='no_level_read':pass
    else:raise ValueError(variant)
    z,u,w=price(pp,b,level_weight,detail_weight,True)
    if variant in ['level_only','no_detail_read']:z=b.z(u[:,:,0])
    if variant in ['detail_only','no_level_read']:z=b.z(u[:,:,1])
    if return_meta:return z,u,w
    return z
def compose(b,z,c,other='mix'):
    return b.z(z+risk(b,c,other))
def main_score(b,pp,c,phase,src,sd,lag=5):
    n=net_for(phase,src,sd,'main',lag)
    state=router_state(pp,b,n)
    z=energy_score(state)
    return compose(b,z,c)
def matched_matrix(phase,k,lag=5):
    b,pp,c,m=operands(k,phase,lag)
    return b,pp,c
INFERENCE='main energy_only fixed_energy fixed_age flat_kernel energy_now recent shared uniform with_bias neural_only no_level_read no_detail_read single_layer'.split()
RETRAIN='instant no_attention no_aux global_fit static_only random level_only detail_only'.split()
SIMPLE='zero raw raw20 rawlag fixed act prior raw60 raw120 draw level detail'.split()
def fixed_parts(b,pp,c):
    for nm in SIMPLE:
        if nm=='act':continue
        yield nm,c[nm]
    yield 'equal_d',fixed(pp,b)['uniform']
def metric_fast(b,z,pm,fee=.0015,start=0,skip=0):
    data=b.fast(z,pm,fee=fee,start=start)[max(0,skip-start):]
    g=data[:,0];q=b.market[b.n-len(g):]
    bt=np.cov(g,q)[0,1]/np.var(q,ddof=1)
    return dict(ar=ar(g),sr=sr(g),mdd=mdd(g),beta=bt,to=data[:,1].mean()*100,cost=data[:,2].mean()*10000.,
        total=np.expm1(np.log1p(g).sum())*100,alpha=(g.mean()-bt*q.mean())*25200.,annvol=g.std(ddof=1)*np.sqrt(252.)*100)
def evaluate(phase,k,lag,args):
    b,pp,c=matched_matrix(phase,k,lag)
    par=ratios(b);start=time.perf_counter()
    local=phase in ('24a','24b')
    if lag!=5:models=['main']
    elif local:models=['main','energy_only','fixed_energy','fixed_age','flat_kernel','energy_now','recent','uniform','neural_only','shared','global_fit','static_only','random']
    else:models=INFERENCE+RETRAIN
    vals=[];memo=[];tasks=[]
    def compute(key,src,sd,z,other='mix'):
        data=[]
        for rule in args.budgets:
            if rule not in par:continue
            pm=par[rule]
            q=metric_fast(b,z,pm)
            data.append(dict(model=key,direction=src+'_'+k,seed=sd,phase=phase,pool=k,rule=rule,control=other,lag=lag,**q))
        return data
    with ThreadPoolExecutor(max_workers=5) as tp:
        def submit(*a):
            tasks.append(tp.submit(compute,*a))
            if len(tasks)>10:tasks[-10].result()
        for key,w in fixed_parts(b,pp,c):
            submit(key,'fixed',0,compose(b,w,c))
        for di in DIRS:
            if di[-1]!=k:continue
            src=di.split('_')[0]
            for sd in SEEDS:
                net=net_for(phase,src,sd,'main',lag)
                state=router_state(pp,b,net)
                for key in models:
                    if key=='random' and src!=k:continue
                    if key in ['fixed_energy','energy_now','uniform'] and (src!=k or sd!=SEEDS[0]):continue
                    if key in RETRAIN:
                        alt=net_for(phase,src,sd,key,lag)
                        z=energy_score(router_state(pp,b,alt),key)
                        del alt
                    else:z=energy_score(state,key)
                    y=compose(b,z,c)
                    submit(key,src,sd,y)
                    if key=='main':
                        # Cross-check the separately implemented generation path of the diagnostic and primary score.
                        v=dual_parts(pp,b,net,'strong')
                        err=np.max(abs(z-v));assert err<1.e-6
                        memo.append(dict(phase=phase,pool=k,direction=di,lag=lag,seed=sd,err=err,alpha=state.a.item(),model_hash=statehash(net)))
                        if lag==5:
                            for other in ['response','liquid','stressed','defence','peer','none','act']:
                                submit(key,src,sd,compose(b,z,c,other),other)
            del state
        vals=[r for task in tasks for r in task.result()]
    log(phase,k,lag,len(vals),round(time.perf_counter()-start,1))
    return vals,memo
def report(df):
    u=df.groupby(['phase','lag','pool','rule','control','model'],as_index=False)[['ar','sr','mdd','beta','to','cost','total','alpha','annvol']].mean()
    write(u,OUT/'energy_pool.csv.gz')
    sel=u[(u.phase=='year')&(u.rule=='flat')&(u.control=='mix')&(u.lag==5)]
    print(sel.pivot(index='model',columns='pool',values=['ar','sr']).round(3).to_string())
    selected=u[(u.model=='main')&(u.lag==5)&(u.phase=='year')&(u.rule=='flat')]
    print(selected.pivot(index='control',columns='pool',values=['ar','sr']).round(3).to_string())
    print(u[(u.phase=='year')&(u.model=='main')&(u.control=='mix')].pivot(index=['lag','rule'],columns='pool',values='sr').round(3).to_string())
    diag=pd.read_csv(OUT/'dual.csv.gz')
    a=df[(df.model=='main')&(df.lag==5)&(df.rule=='flat')&(df.control=='mix')]
    d=diag[(diag.model=='strong')&(diag.rule=='flat')&(diag.control=='mix')]
    q=a.merge(d,on=['direction','seed','phase'],suffixes=('_new','_old'))
    assert len(q)==len(a)==len(d)
    err=abs(q.ar_new-q.ar_old).max()
    assert err<1.e-6
    log('strong vs main exact AR error',err,len(q))
def main(args):
    out=[];memo=[]
    for lag in args.lags:
        for ph in args.phases:
            if lag!=5 and ph not in ['val','year']:continue
            for k in POOLS:
                path=VIZ/f'energy_{ph}_{k}_L{lag}.csv.gz'
                verify=path.with_suffix('.audit.csv')
                if path.exists() and verify.exists() and not args.redo:
                    u=pd.read_csv(path);m=pd.read_csv(verify)
                else:
                    a,v=evaluate(ph,k,lag,args)
                    u=pd.DataFrame(a);m=pd.DataFrame(v)
                    write(u,path);write(m,verify);gc.collect()
                out.append(u);memo.append(m)
    df=pd.concat(out,ignore_index=True)
    write(df,OUT/'energy.csv.gz')
    write(pd.concat(memo,ignore_index=True),OUT/'energy_model_audit.csv')
    report(df)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--phases',nargs='+',default=['year','val','24a','24b'])
    a.add_argument('--lags',nargs='+',type=int,default=[5,1,0])
    a.add_argument('--budgets',nargs='+',default=['flat','unit','tilt','original'])
    a.add_argument('--redo',action='store_true')
    main(a.parse_args())
