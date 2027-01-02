"""Disentangle within-day and between-day scale preferences. Index-by-index, no future information."""
from chrono import *
from scipy.ndimage import maximum_filter1d
from itertools import product
def operands(k,phase,lag=5):
    p=Pool(k);days=dayset(p,phase)
    b=Book(p,days,anchors=phase in ['year','val','full'])
    pp=get_panel(k,days,False,lag)
    c=context(p,b);m=market(p,b.days)
    v=b.v
    q=prefix(np.log1p(p.t['ret'].clip(-.3,.3)))
    idx=b.days+1
    d=q[idx]-maximum_filter1d(q,size=120,axis=0,origin=59,mode='nearest')[idx]
    c['draw']=b.z(d,3.)
    c['strength']=b.z(c['act']+c['draw'])
    c['peer2']=b.z(c['response']+c['stressed'])
    c['interest']=b.z(c['response']+c['act'])
    c['trend_base']=b.z(c['raw20']+c['response'])
    c['rawlag']=b.z((q[idx-lag]-q[idx-lag-20]),3.)
    return b,pp,c,m
def checkpoint(phase,src,seed,mode='full',lag=5,epoch=4):
    path=gatefile('year' if phase=='full' else phase,src,mode,seed,epoch,lag)
    meta=json.loads(path.with_name(path.name.replace(f'_{epoch}_lag','_4_lag')).with_suffix('.json').read_text())
    meta=[m for m in meta if m['epoch']==epoch][0]
    net=get_gate(path,mode)
    assert gate_hash(net)==meta['hash']
    return net
def pooled(pp,b,p):
    x=pp.x[:,MEM-1:]
    f=torch.stack([(p[:,:,0]*x[...,0]).sum(-1)*pp.raw[:,MEM-1:,2]/.02,(p[:,:,1]*x[...,1]).sum(-1)],-1)
    z=torch_z(f,pp.valid)
    return to_dense(pp,b,torch_z(z.sum(-1),pp.valid,None).cpu().numpy())
def center(u,v):
    return (u*v[:,:,None,None]).sum(0,keepdim=True)/v.sum(0)[None,:,None,None]
@torch.no_grad()
def components(net,pp,b):
    orig,w,z,p=output(net,pp,b,weights_out=True)
    # The log ratios remove arbitrary offsets in the softmax input.
    lg=p.clamp_min(1.e-12).log()
    lg=lg-lg.mean(-1,keepdim=True)
    common=center(lg,pp.valid)
    local=lg-common
    prior=net.global_logits[None,None]
    prior=prior-prior.mean(-1,keepdim=True)
    return NS(prob=p,raw=lg,common=common,local=local,prior=prior,parts=z,stock=orig)
def smooth96(x,alpha):
    n=x.size(1)-MEM+1
    age=weights(alpha,MEM,x.device)
    mat=F.pad(age.flip(0),(n-1,n-1)).unfold(0,x.shape[1],1).flip(0)
    sx=x.transpose(1,-1).contiguous()
    out=sx.flatten(0,-2)@mat.T
    return out.view(*sx.shape[:-1],n).transpose(1,-1)
@torch.no_grad()
def consistency(pp,alpha=.75):
    # Every scale sees only endpoint data and its trailing fractional average.
    x=pp.x
    m=smooth96(x,torch.tensor(alpha,device=x.device))
    now=x[:,MEM-1:]
    a,d,e,j,h=now.unbind(-1)
    u,v,w,g,t=m.unbind(-1)
    p=lambda a,b:torch.stack([a,b],2)
    energy=p(w,w)
    agree=p(a.tanh()*u.tanh(),d.tanh()*v.tanh())
    vol=p(a.tanh()*h.tanh(),d.tanh()*h.tanh())
    close=p((a-u).abs(),(d-v).abs())
    balance=p(g.abs(),g.abs())
    coord=p(a.tanh()*d.tanh(),a.tanh()*d.tanh())
    rel=p(a.abs(),d.abs())
    return dict(strong=energy,smooth=-energy,persistent=agree,opposite=-agree,volume=vol,diverge=-vol,
        distance=close,stable=-close,balanced=balance,align=coord,conflict=-coord,intense=rel,quiet=-rel)
@torch.no_grad()
def band_set(pp,b,net,short=False):
    g=components(net,pp,b)
    yield 'full',g.stock
    yield 'mean',pooled(pp,b,torch.zeros_like(g.prob).fill_(1./BANDS))
    variations=dict(local=g.local,common=g.common,prior=g.prior,learned=g.raw-g.prior,
       centered=g.local+g.prior,half=.5*g.raw,negative=-g.raw,contrast=-g.local,
       negativeprior=-g.prior,negativecommon=-g.common,stronglocal=2.*g.local,negativelearned=g.prior-g.raw,sharper=2.*g.raw)
    for name,w in variations.items():
        yield name,pooled(pp,b,w.softmax(-1))
    if short:return
    for label,v in consistency(pp).items():
        for scale in [1.,2.]:
            yield f'{label}{int(scale)}',pooled(pp,b,(v*scale).softmax(-1))
def screen(phase,k,seeds,short):
    b,pp,c,m=operands(k,phase)
    par={nm:v for nm,v in ratios(b).items() if nm in ['unit','flat','tilt']}
    start=time.perf_counter()
    def go(key,seed,name,z):
        out=[]
        for mode,params in par.items():
            path=b.fast(z,params)
            r=path[:,0];bb=b.market
            out.append(dict(phase=phase,pool=k,seed=seed,signal=key,control=name,budget=mode,ar=ar(r),sr=sr(r),
                mdd=mdd(r),beta=np.cov(r,bb)[0,1]/np.var(bb,ddof=1),to=100*path[:,1].mean()))
        return out
    with ThreadPoolExecutor(max_workers=5) as tp:
        tasks=[]
        def feed(name,z,sd):
            for ctrl,add in [('response',c['response']),('liquid',c['response']+c['act']),('mix',c['response']+.5*c['act'])]:
                tasks.append(tp.submit(go,name,sd,ctrl,b.z(z+add)))
                if len(tasks)>10:tasks[-10].result()
        for nm in ['fixed','raw20','raw','rawlag','raw60','draw','zero','prior']:
            feed(nm,c[nm],0)
        for sd in seeds:
            for key,z in band_set(pp,b,checkpoint(phase,k,sd),short or sd!=seeds[0]):
                if key=='mean' and sd!=seeds[0]:continue
                feed(key,z,sd)
            z=output(checkpoint(phase,k,sd,'static'),pp,b)[0]
            feed('static',z,sd)
        rows=[r for task in tasks for r in task.result()]
    log(k,phase,len(rows),round(time.perf_counter()-start,1))
    return rows
def report(df,suffix):
    a=df.groupby(['phase','pool','signal','control','budget'],as_index=False)[['ar','sr','mdd','beta','to']].mean()
    write(a,OUT/(suffix+'_pool.csv.gz'))
    h=a.pivot(index=['signal','control','budget'],columns=['phase','pool'],values='sr')
    if h.shape[1]!=12:return
    x=h['year'].copy()
    x['early']=h.drop('year',level=0,axis=1).mean(1)
    x['year']=x[['A','B','C']].mean(1)
    x['balance']=.5*(x['early']+x['year'])
    x['floor']=h.min(1)
    write(x.reset_index(),OUT/(suffix+'_compare.csv'))
    print(x.nlargest(12,'balance').round(3).to_string())
    for budget in ['unit','flat','tilt']:
        t=x.xs(budget,level=2).xs('response',level=1)
        print(budget,t.nlargest(6,'year').round(3).to_string())
        print(t.loc[['mean','full','static','local','contrast','common']].round(3).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--phases',nargs='+',default=['24a','24b','val','year'])
    a.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a.add_argument('--label',default='coherence')
    a.add_argument('--short',action='store_true')
    args=a.parse_args();tot=[]
    for phase in args.phases:
        for k in POOLS:
            path=VIZ/f'{args.label}_{phase}_{k}.csv.gz'
            if path.exists():v=pd.read_csv(path)
            else:
                v=pd.DataFrame(screen(phase,k,args.seeds,args.short))
                write(v,path);gc.collect()
            tot.append(v)
    report(pd.concat(tot),args.label)
