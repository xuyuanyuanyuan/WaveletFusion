"""Stock-level learned amplitude attenuation and signed change routing. Separate, auditable accounts."""
from reliability import *
def read_policy(b,score,where):
    return b.z(score+where)
@torch.no_grad()
def dual_parts(pp,b,net,kind='calm',debug=False,aux=None):
    if aux is None:g=components(net,pp,b)
    else:g=aux
    lg=g.raw-g.prior
    x=pp.x[:,MEM-1:];mag=x[...,0].abs()
    aa=lg[:,:,0];dd=lg[:,:,1]
    first=-mag+.5*aa;second=dd
    if kind=='simple':first=-mag
    elif kind=='nobias':first=aa
    elif kind=='full':first,second=g.raw.unbind(2)
    elif kind=='uniform':first=torch.zeros_like(aa);second=torch.zeros_like(dd)
    elif kind=='onlyprice':second=torch.zeros_like(dd)
    elif kind=='onlychange':first=torch.zeros_like(aa)
    elif kind=='calm0':first=-mag;second=torch.zeros_like(dd)
    elif kind=='joint':first=-mag+.5*g.raw[:,:,0];second=g.raw[:,:,1]
    elif kind=='strong':
        ew=smooth96(pp.x[...,2],net.alpha())
        first=2.*ew+.5*aa;second=2.*ew+.5*dd
    elif kind=='energy0':
        ew=smooth96(pp.x[...,2],torch.tensor(.75,device=DEV));first=2.*ew;second=2.*ew
    elif kind=='shared':
        x0=center(lg,pp.valid)
        first=-mag+.5*x0[:,:,0]
        second=x0[:,:,1].expand_as(dd)
    elif kind=='individual':
        x0=lg-center(lg,pp.valid)
        first=-mag+.5*x0[:,:,0]
        second=x0[:,:,1]
    elif kind=='soft':first=-.5*mag+.25*aa;second=.5*dd
    elif kind=='flip':first=-mag-.5*aa;second=-dd
    elif kind=='trend':second=torch.zeros_like(dd)
    elif kind=='detail':first=torch.zeros_like(aa)
    elif kind not in ('calm','static','local','instant','noaux','random','interaction'):raise KeyError(kind)
    s,u,w=price(pp,b,first,second,True)
    if kind=='trend':s=b.z(u[:,:,0])
    if kind=='detail':s=b.z(u[:,:,1])
    if debug:return s,u,w
    return s
def risk(b,c,mode='mix'):
    if mode=='mix':return c['response']+.5*c['act']
    if mode=='response':return c['response']
    if mode=='liquid':return c['response']+c['act']
    if mode=='stressed':return c['stressed']+.5*c['act']
    if mode=='defence':return c['defence']+.5*c['act']
    if mode=='peer':return c['peer']+.5*c['act']
    if mode=='none':return 0.
    if mode=='act':return .5*c['act']
    raise KeyError(mode)
def gate_by_kind(phase,src,seed,kind='calm',lag=5):
    if kind=='random':
        torch.manual_seed(seed)
        return Gate('full').to(DEV).eval()
    elif kind=='uniform':
        torch.manual_seed(17)
        return Gate('mean').to(DEV).eval()
    mode=kind if kind in ['trend','detail','static','local','instant','noaux','interaction'] else 'full'
    return checkpoint(phase,src,seed,mode,lag)
@torch.no_grad()
def make_dual(pp,b,phase,src,sd,kind,lag=5):
    net=gate_by_kind(phase,src,sd,kind,lag)
    # A static model is trained to fit an intercept. Removing that intercept would trivially give uniform weights.
    return dual_parts(pp,b,net,'joint' if kind=='static' else kind)
def scores_for_test(b,pp,c,ph,sd,src,args):
    net=checkpoint(ph,src,sd)
    with torch.no_grad():
        g=components(net,pp,b)
        for key in args.signals:
            if key in ['static','random','local','instant','trend','detail','noaux']:
                if key=='random' and src!=b.k:continue
                if ph in ('24a','24b') and key not in ('static','random'):continue
                z=make_dual(pp,b,ph,src,sd,key)
            else:z=dual_parts(pp,b,net,key,False,g)
            yield key,'mix',b.z(z+risk(b,c,'mix'))
            if key=='calm' and args.ablate:
                for variant in ['response','liquid','defence','peer','none','act','stressed']:
                    yield key,variant,b.z(z+risk(b,c,variant))
def local_comparisons(b,pp,c):
    net=gate_by_kind('year',b.k,17,'uniform')
    for name in ['uniform','calm0','energy0']:
        yield name,dual_parts(pp,b,net,name)
    y=fixed(pp,b)
    yield 'linear',y['uniform']
    for name in ['zero','fixed','raw20','raw60','raw120','raw','rawlag','prior','draw','level','detail']:
        yield name if name not in ['level','detail'] else name+'_fixed',c[name]
def assess(k,phase,args):
    b,pp,c,m=operands(k,phase)
    par=ratios(b)
    add=risk(b,c)
    rows=[];tasks=[];ti=time.perf_counter()
    def go(key,src,sd,y,other):
        out=[]
        for rule in args.budgets:
            if rule not in par:continue
            row=record(b,y,par[rule])
            out.append(dict(phase=phase,direction=src+'_'+k,pool=k,model=key,seed=sd,control=other,rule=rule,**row))
        return out
    with ThreadPoolExecutor(max_workers=5) as tp:
        def submit(*a):
            tasks.append(tp.submit(go,*a))
            if len(tasks)>10:tasks[-10].result()
        for name,z in local_comparisons(b,pp,c):
            submit(name,'fixed',0,b.z(z+add),'mix')
        for di in DIRS:
            if di[-1]!=k:continue
            src=di.split('_')[0]
            for sd in SEEDS:
                for name,ctrl,y in scores_for_test(b,pp,c,phase,sd,src,args):
                    submit(name,src,sd,y,ctrl)
        rows=[row for t in tasks for row in t.result()]
    log(k,phase,len(rows),round(time.perf_counter()-ti,1))
    return rows
def compare_dual(df):
    r=pd.read_csv(OUT/'reallocated_refs.csv')
    metrics=['ar','sr','beta','mdd','to','cost','total']
    by=df.groupby(['phase','direction','pool','model','control','rule'],as_index=False)[metrics].mean()
    a=by[(by.phase=='year')&(by.model=='calm')&(by.control=='mix')]
    targets=r[r.ref=='all49'].rename(columns={'policy':'rule','ar':'base_ar','sharpe':'base_sr'})
    q=a.merge(targets[['rule','direction','base_ar','base_sr']],on=['rule','direction'])
    q['gap_ar']=q.ar-q.base_ar;q['gap_sr']=q.sr-q.base_sr
    q['both']=((q.gap_ar>0)&(q.gap_sr>0)).astype(int)
    print(q.groupby('rule').both.sum().to_string())
    print(q[q.rule=='flat'][['direction','ar','sr','beta','mdd','gap_ar','gap_sr']].round(3).to_string(index=False))
    u=by.groupby(['phase','rule','control','pool','model'],as_index=False)[metrics].mean()
    v=u[(u.rule=='flat')&(u.control=='mix')].pivot_table(index='model',columns='phase',values='sr')
    if 'year' in v:
        v['early']=v.drop('year',axis=1).mean(1)
        print(v.sort_values('year',ascending=False).round(3).to_string())
    return q,u
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--phases',nargs='+',default=['24a','24b','val','year'])
    a.add_argument('--budgets',nargs='+',default=['unit','flat','tilt'])
    a.add_argument('--signals',nargs='+',default='calm strong full simple nobias onlyprice onlychange joint shared individual soft flip static random local instant trend detail noaux'.split())
    a.add_argument('--label',default='dual')
    a.add_argument('--ablate',action='store_true')
    a.add_argument('--redo',action='store_true')
    args=a.parse_args();rows=[]
    for phase in args.phases:
        for k in POOLS:
            path=VIZ/f'{args.label}_{k}_{phase}.csv.gz'
            if path.exists() and not args.redo:m=pd.read_csv(path)
            else:
                m=pd.DataFrame(assess(k,phase,args))
                write(m,path);gc.collect()
            rows.append(m)
    df=pd.concat(rows,ignore_index=True)
    q,u=compare_dual(df)
    write(q,OUT/f'{args.label}_gaps.csv')
    write(u,OUT/f'{args.label}_pool.csv.gz')
    write(df,OUT/f'{args.label}.csv.gz')
