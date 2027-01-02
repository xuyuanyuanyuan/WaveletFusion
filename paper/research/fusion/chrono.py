"""Re-fit each of the earlier half-years. All controls use the same score-to-order conversion."""
from router import *
from routetest import fixed
from matched import context
from wavebank import *
from concurrent.futures import ThreadPoolExecutor
from scan3 import levels_for
TRAIN_DATE={'24a':'2023-12-28','24b':'2024-06-27','val':'2024-12-30','year':'2025-06-27'}
def dayset(p,phase):
    if phase in ['24a','24b']:
        lo,hi={'24a':('2024-01-01','2024-06-30'),'24b':('2024-07-01','2024-12-31')}[phase]
        return np.flatnonzero((p.d>=lo)&(p.d<=hi))-1
    return dates(p,phase)
def ratios(b):
    c=market(b.p,b.days)
    par=levels_for(b,c)
    out=dict(unit=b.param(1.,6.),flat=b.param(1.,12.),tilt=b.param(1.5,12.),
      wave=b.param(1.+.6*np.tanh(c['idx_aW']-c['idx_dW']),12.))
    if b.p.d[b.days[0]]>='2025-06-27':out['original']=b.param()
    return out
def trace(phase,k,lag=5,modes=('full','static'),seeds=SEEDS,controls=True,include=False):
    p=Pool(k)
    days=dayset(p,phase)
    b=Book(p,days,anchors=phase in ['val','year'])
    pp=get_panel(k,b.days,False,lag=lag)
    ref=fixed(pp,b)
    if phase in TRAIN_DATE:assert p.d[days[0]]>=TRAIN_DATE[phase]
    par=ratios(b)
    c=context(p,b)
    v=ref['sector']
    assert np.max(abs(v-c['response']))<1.e-5
    sig={'uniform':b.z(ref['uniform']+v)}
    sig['mean']=b.z(output(Gate('mean').to(DEV).eval(),pp,b)[0]+v)
    for name in ['fixed_joint','zero','response','raw_joint','raw20_joint','raw60_joint','raw120_joint','act_joint','prior','stressed','Q']:
        if name in c:sig[name]=c[name]
    out=[];tasks=[];ti=time.perf_counter()
    def run(nm,sd,src,z,rule):
        y=record(b,z,par[rule])
        return dict(model=nm,direction=src+'_'+k,phase=phase,lag=lag,seed=sd,rule=rule,pool=k,
          start=p.d[days[0]+1],end=p.d[days[-1]+1],first_origin=p.d[days[0]],days=len(days),**y)
    with ThreadPoolExecutor(max_workers=5) as tp:
        def queue(nm,sd,src,z):
            for rule in par:tasks.append(tp.submit(run,nm,sd,src,z,rule))
            if len(tasks)>20:tasks[-20].result()
        if controls:
            for key,z in sig.items():queue(key,0,'fixed',b.z(z))
        for di in DIRS:
            if di[-1]!=k:continue
            src=di.split('_')[0]
            for sd in seeds:
                for md in modes:
                    fn=gatefile(phase,src,md,sd,4,lag)
                    meta=json.loads(fn.with_suffix('.json').read_text())[-1]
                    assert meta['max_exit']<=p.d[days[0]] and meta['max_exit']<=TRAIN_DATE[phase]
                    net=get_gate(fn,md)
                    assert statehash(net)==meta['hash']
                    z,w=output(net,pp,b)
                    queue(md,sd,src,b.z(z+v))
                    if include and md=='full':
                        queue('stock',sd,src,z)
                        queue('down_both',sd,src,b.z(z+2.*c['stressed']))
                        queue('liquid',sd,src,b.z(z+v+c['act']))
        rows=[x.result() for x in tasks]
    log('chronology',phase,k,lag,len(rows),round(time.perf_counter()-ti,1))
    return rows
def main(args):
    allrows=[]
    for lag in args.lags:
        for ph in args.phases:
            tmp=VIZ/f'{args.label}_{ph}_{lag}.csv.gz'
            if tmp.exists() and not args.redo:table=pd.read_csv(tmp)
            else:
                data=[]
                for k in POOLS:
                    data+=trace(ph,k,lag,args.modes,args.seeds,True,args.include)
                    gc.collect()
                table=pd.DataFrame(data);write(table,tmp)
            allrows.append(table)
    m=pd.concat(allrows,ignore_index=True)
    u=m.groupby(['phase','lag','model','rule','pool'],as_index=False)[['ar','sr','beta','to','mdd','cost','total']].mean()
    write(m,OUT/f'{args.label}.csv.gz');write(u,OUT/f'{args.label}_pool.csv')
    print(u[u.rule=='flat'].pivot_table(index=['lag','model'],columns='phase',values='sr').round(3).to_string())
    print(u[(u.model=='full')].pivot_table(index=['lag','phase','rule'],columns='pool',values=['ar','sr','beta']).round(3).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--phases',nargs='+',default=['24a','24b','val','year'])
    a.add_argument('--lags',nargs='+',type=int,default=[5])
    a.add_argument('--modes',nargs='+',default=['full','static'])
    a.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a.add_argument('--label',default='chrono')
    a.add_argument('--include',action='store_true')
    a.add_argument('--redo',action='store_true')
    main(a.parse_args())
