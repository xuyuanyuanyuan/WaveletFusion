"""Temporal and gradient checks. Forecast and screening evaluation for all directions."""
from router import *
from annual1 import compare,summary
from scales import cross_scale
from scan3 import levels_for
def fixed(pp,book):
    mu=pp.raw[:,MEM-1:,:2]
    q=torch_z(mu,pp.valid)
    pure=to_dense(pp,book,torch_z(q.sum(-1),pp.valid,None).cpu().numpy())
    return {k:to_dense(pp,book,v.cpu().numpy()) for k,v in pp.ctrl.items()}|{'uniform':pure}
def checks():
    p=Pool('A')
    with np.load(p.p/'tape.npz') as h:
        for k in ['industry','amount']:p.t[k]=h[k]
    days=dates(p,'val')
    pp=get_panel('A','val',False)
    b=Book(p,'val')
    ctl=fixed(pp,b)
    raw=cross_scale(p,days)
    check=np.abs(ctl['uniform']-b.z(raw['return']+raw['change'])).max()
    chk=np.abs(ctl['sector']-b.z(raw['Ib240']+raw['down120'])).max()
    log('uniform controls',check,chk)
    assert check<2e-5 and chk<2e-5
    for j in (3,54,-1):
        i=days[j]-5
        idx=np.flatnonzero(pp.valid[:,j].cpu().numpy())[:7]
        names=pp.keys[idx]
        r=p.t['ret'][:i+1,names].clip(-.3,.3)
        vol=np.sqrt((r[-120:]**2).mean(0)).clip(.005,.1)
        x=np.log1p(r)
        a=[];d=[];q=[]
        amt=np.log(np.maximum(p.t['amount'][:i+1,names],1.))
        amt=np.where(p.t['live'][:i+1,names]&np.isfinite(amt),amt,np.nan)
        for t in range(1,len(amt)):amt[t]=np.where(np.isfinite(amt[t]),amt[t],amt[t-1])
        amt=np.nan_to_num(amt)
        for h in range(1,121):
            m=x[-h:].sum(0);n=x[-2*h:-h].sum(0)
            a.append(np.arcsinh((m+n)/(np.sqrt(2*h)*vol)))
            d.append(np.arcsinh((m-n)/(np.sqrt(2*h)*vol)))
            q.append(np.clip(amt[-h:].mean(0)-amt[-2*h:-h].mean(0),-4.,4.))
        a=np.array(a);d=np.array(d)
        want=np.stack([basis()@u for u in (a,d,np.log1p(d*d),a*np.tanh(d),q)],-1).transpose(1,0,2)
        real=pp.x[idx,MEM-1+j%len(days)].cpu().numpy()
        np.testing.assert_allclose(real,want,atol=5.e-6,rtol=1.e-5)
    t=get_panel('A','val',True)
    ix=slice(50,63)
    rec=[]
    for mode in MODES:
        torch.manual_seed(17);net=Gate(mode).to(DEV)
        a=t.x[ix].clone();r=t.raw[ix].clone();m=t.mask[ix];y=t.y[ix]
        l=net.fit_loss(a,r,y,m);l.backward()
        grads={k:float(u.grad.norm()) if u.grad is not None else 0. for k,u in net.named_parameters() if u.requires_grad}
        if mode=='full':
            assert grads['order']>0 and grads['cross.weight']>0 and grads['global_logits']>0
        with torch.no_grad():
            f,q,_=net(a,r)
            if mode in ('trend','detail'):
                ix0=[1,2,3] if mode=='trend' else [0,3]
                xx=a.clone();xx[...,ix0]=torch.randn_like(xx[...,ix0])
                x0,x1,x2=net(xx,r)
                assert torch.equal(x0,f) and torch.equal(x1,q) and torch.equal(x2,net(a,r)[2])
                assert torch.equal(net.fit_loss(a,r,y,m),net.fit_loss(xx,r,y,m))
            attn=q.cpu().numpy().astype(float)@basis()
            assert np.min(attn)>=0 and abs(attn.sum(-1)-1.).max()<3e-7
            b1,b2,_=net(a[:,:-27],r[:,:-27])
            a[:,-27:]=torch.randn_like(a[:,-27:])
            r[:,-27:]=torch.randn_like(r[:,-27:])
            u,d,_=net(a,r)
            err=max((f[:,:-27]-b1).abs().max().item(),(q[:,:-27]-b2).abs().max().item(),
                    (f[:,:-27]-u[:,:-27]).abs().max().item(),(q[:,:-27]-d[:,:-27]).abs().max().item())
            response=(u[:,-27:]-f[:,-27:]).abs().max().item()
            assert err<2e-5 and response>.1
        a=t.x[ix].clone();r=t.raw[ix].clone()
        gg={name:v.grad.clone() for name,v in net.named_parameters() if v.grad is not None}
        net.zero_grad(set_to_none=True);net.matmul_memory=True
        mat=net.fit_loss(a,r,y,m)
        mat.backward()
        delta=max((gg[name]-v.grad).abs().max().item() for name,v in net.named_parameters() if v.grad is not None)
        assert delta<1.e-5 and abs(mat.item()-l.item())<2.e-6
        if mode in ['detail','trend']:
            a.requires_grad_(True)
            net.fit_loss(a,r,y,m).backward()
            assert a.grad[...,ix0].count_nonzero()==0
        rec.append(dict(mode=mode,loss=l.item(),prefix_err=err,future_response=response,grad_diff=delta,**grads))
        log(mode,round(l.item(),5),err,response,grads.get('order'))
    write(rec,OUT/'gate_checks.csv')
def entropy(w):
    return -np.sum(w*np.log(w.clip(1.e-16)),axis=-1)
def details(w,source,target,seed,epoch,pp,net,case):
    widths=np.arange(1,WIDTH+1)
    rows=[]
    for col,typ in enumerate(['level','change']):
        q=w[:,col]
        mean=q@widths
        hh=np.exp(entropy(q))
        pct=np.cumsum(q,axis=1)
        median=np.argmax(pct>=.5,axis=1)+1
        for j in [0,1,2,3,4,-1]:
            if j==-1:sl=slice(None);date='mean'
            else:
                i=[0,len(q)//4,len(q)//2,3*len(q)//4,len(q)-1][j]
                sl=slice(i,i+1);date=pp.days[i]
            z=q[sl].mean(0)
            rows.append(dict(source=source,target=target,seed=seed,epoch=epoch,mode=case,side=typ,date=date,
                    alpha=net.alpha().item() if case not in ['mean','static','instant'] else np.nan,
                    mean_d=float(mean[sl].mean()),median_d=float(median[sl].mean()),mode_d=z.argmax()+1,
                    sd_day=float(mean[sl].std()),eff=float(hh[sl].mean()),w16=z[:16].sum(),w48=z[16:48].sum(),w120=z[48:].sum()))
    return rows
def runbook(k,phase,mode,epochs,seeds,lag,controls=False,detail=False):
    inp='full' if phase=='locked' else phase
    fit='val' if phase=='val' else 'year'
    p=Pool(k);book=Book(p,inp)
    pp=get_panel(k,inp,False,lag)
    pars=levels_for(book,market(p,book.days))
    fixed_scores=fixed(pp,book)
    pz=fixed_scores['sector'];b=book.z
    params={n:ps.copy() for n,ps in pars.items() if n in ['common','one','bull','tilt','wave','trend','two']}
    for n in params:
        if n not in ('common','bull'):params[n][:,1]=12.
    rows=[];meta=[]
    def sim(label):
        name,di,seed,epoch,y,rule=label
        par=params[rule]
        ans=record(book,y,par)
        return dict(direction=di,seed=seed,epoch=epoch,mode=name,phase=phase,rule=rule,lag=lag,pool=k,**ans)
    tasks=[];st=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        if controls:
            z=fixed_scores
            keys=dict(uniform=recombine(book,z['uniform'],pz),raw20=recombine(book,z['raw20'],pz),
                      raw=recombine(book,z['raw'],pz),response=b(pz),beta=b(z['beta']),zero=np.zeros(book.shape),
                      exposure_only=b(z['negative']),Q=b(book.Q),beta240=b(z['beta240']),StockTrend=b(book.trend))
            for model,score in keys.items():
                for rule in params:tasks.append(pool.submit(sim,(model,'fixed_'+k,0,0,score,rule)))
        for d in DIRS:
            if d[-1]!=k:continue
            src=d.split('_')[0]
            for seed in seeds:
                for epoch in epochs:
                    for case in mode:
                        if case in ('random','mean'):
                            if src!=k:continue
                            torch.manual_seed(seed);net=Gate('full' if case=='random' else 'mean').to(DEV).eval()
                        else:
                            path=gatefile(fit,src,case,seed,epoch,lag)
                            if not path.exists():raise FileNotFoundError(str(path))
                            net=get_gate(path,case)
                        score,w=output(net,pp,book)
                        y=recombine(book,score,pz)
                        meta.extend(details(w,src,k,seed,epoch,pp,net,case))
                        for rule in params:tasks.append(pool.submit(sim,(case,d,seed,epoch,y,rule)))
                        if detail:tasks.append(pool.submit(sim,(case+'_stock',d,seed,epoch,score,'tilt')))
                        if len(tasks)>24:tasks[-24].result()
        rows=[t.result() for t in tasks]
    log(k,phase,len(rows),round(time.perf_counter()-st,1))
    return rows,meta
def report(df,label):
    ref=pd.read_csv(OUT/'archive_references.csv')
    data=df[~df.direction.str.startswith('fixed')]
    sub=data[~data['mode'].isin(['random','mean','random_stock','mean_stock'])]
    tv=sub.groupby(['direction','mode','epoch','rule','pool'],as_index=False).mean(numeric_only=True).rename(columns={'sr':'sharpe'})
    raw=df.groupby(['pool','mode','epoch','rule'],as_index=False)[['ar','sr','mdd','to','beta']].mean()
    write(raw,OUT/f'{label}_pool.csv')
    if len(tv):
        records=[]
        for tag in ['close','evening','all_archives']:
            r=ref[ref.scope==tag].set_index('direction')
            q=tv.copy()
            q['ar_ref']=q.direction.map(r.ar);q['sharpe_ref']=q.direction.map(r.sharpe);q['ref']=tag
            records.append(q)
        for tag in ['text20','text33']:
            m=refset()
            r=m[(m.ref==tag)&(m.phase=='year')].set_index('direction')
            q=tv.copy()
            q['ar_ref']=q.direction.map(r.ar);q['sharpe_ref']=q.direction.map(r.sharpe);q['ref']=tag
            records.append(q)
        z=pd.concat(records,ignore_index=True)
        z['gap_ar']=z.ar-z.ar_ref;z['gap_sr']=z.sharpe-z.sharpe_ref
        z['win_ar']=(z.gap_ar>0).astype(int);z['win_sr']=(z.gap_sr>0).astype(int)
        z['both']=z.win_ar*z.win_sr;z['hit5']=((z.gap_ar>=5)&(z.gap_sr>=.5)).astype(int);z['hit10']=((z.gap_ar>=10)&(z.gap_sr>=.5)).astype(int)
        tab=summary(z,['mode','epoch','rule'])
        write(tab,OUT/f'{label}_wins.csv');write(z,OUT/f'{label}_gap.csv.gz')
        print(tab[(tab['mode']=='full')&(tab.ref.isin(['close','evening']))& (tab.epoch==4)].round(3).to_string(index=False))
    print(raw[(raw.rule=='tilt')&raw.epoch.isin([0,4])].pivot_table(index='mode',columns='pool',values=['ar','sr']).round(3).to_string())
def main(args):
    if args.phase=='checks':return checks()
    rows=[];trace=[]
    for key in args.pools:
        rr,tt=runbook(key,args.phase,args.modes,args.epochs,args.seeds,args.lag,args.controls,args.detail)
        rows.extend(rr);trace.extend(tt);gc.collect()
    df=pd.DataFrame(rows)
    write(df,OUT/(args.label+'.csv.gz'))
    write(trace,OUT/(args.label+'_routes.csv.gz'))
    if args.phase=='year':report(df,args.label)
    else:print(df[df.rule=='tilt'].groupby(['mode','epoch'])[['ar','sr','mdd','beta']].mean().round(3).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('phase',choices=['checks','val','year'])
    a.add_argument('--modes',nargs='+',default=['full'])
    a.add_argument('--pools',nargs='+',default=list(POOLS))
    a.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    a.add_argument('--epochs',nargs='+',type=int,default=[4])
    a.add_argument('--lag',type=int,default=5)
    a.add_argument('--controls',action='store_true')
    a.add_argument('--detail',action='store_true')
    a.add_argument('--label',default='gate_result')
    main(a.parse_args())
