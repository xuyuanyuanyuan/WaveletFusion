"""Disentangle the two paths on the extended horizon. Retain compact reproducible daily ledgers."""
from final_run import *
from scipy.stats import rankdata
MODES_EXT=['main','uniform','fixed_energy','energy_only','neural_only','fixed_age','flat_kernel','energy_now','recent','shared','no_level_read','no_detail_read','instant','no_attention','no_aux','static_only','global_fit','level_only','detail_only','random']
LOCAL=['fixed_energy','uniform','energy_now']
SIMPLE_EXT=['raw20','rawlag','raw','prior','raw60','raw120','zero','fixed','level','detail']
def label_rank(p,days,b,h=5):
    y=p.labels(h)[days].astype(float)
    ok=np.isfinite(y)&b.v
    ok[days+h+1>days[-1]+1]=False
    ranks=rankdata(np.where(ok,y,np.nan),axis=1,nan_policy='omit')
    return ok,standard(ranks,ok),np.nan_to_num(y)
def inspect_signal(z,labels):
    out={}
    for h,(ok,ranks,y) in labels.items():
        r=rankdata(np.where(ok,z,np.nan),axis=1,nan_policy='omit')
        zz=standard(r,ok)
        valid=ok.sum(1)>50
        ric=((zz*ranks).sum(1)/ok.sum(1).clip(1))[valid]
        count=ok.sum(1,keepdims=True)
        hi=(r>count*.8)&ok;lo=(r<=count*.2)&ok
        dx=((y*hi).sum(1)/hi.sum(1).clip(1)-(y*lo).sum(1)/lo.sum(1).clip(1))[valid]
        out.update({f'ri{h}':ric.mean(),f'ls{h}':dx.mean()*10000})
    return out
@torch.no_grad()
def route_stats(b,pp,c,z,u,w,d,sd,alpha,part):
    # Aggregate the actual weights after the second softmax, mapped back to all d.
    v=pp.valid.cpu().numpy().astype(bool)
    days=pp.idx;count=v.sum(0)
    probs=w.cpu().numpy()
    base=basis()
    a=base@np.arange(1,121)
    assert np.abs(probs.sum(-1)-1.).max()<5e-7 and probs.min()>=0
    group=(probs*v[:,:,None,None]).sum(0)/count[:,None,None]
    dist=group@base
    exp=probs@a
    mu=dist@np.arange(1,121)
    sdwidth=(((exp-mu[None])**2*v[:,:,None]).sum(0)/count[:,None])**.5
    v1=dist[1:]-dist[:-1]
    delta=np.vstack([np.zeros((1,2)),abs(v1).sum(2)*.5])
    ent=-(dist*np.log(np.clip(dist,1.e-15,None))).sum(2)
    age=np.diff((np.arange(MEM+1)/MEM)**alpha)
    rec=[]
    for j,kind in enumerate(['level','detail']):
        rec.append(pd.DataFrame(dict(direction=d,seed=sd,branch=kind,phase=part,alpha=alpha,age=age@np.arange(MEM),
            half=np.searchsorted(age.cumsum(),.5)+1,recent20=age[:20].sum(),origin=pp.days,endpoint=b.p.d[days-5],date=b.p.d[days+1],
            n=count,mean_d=mu[:,j],stock_sd=sdwidth[:,j],mass_short=dist[:,j,:16].sum(-1),mass_mid=dist[:,j,16:48].sum(-1),
            mass_long=dist[:,j,48:].sum(-1),median_d=(dist[:,j].cumsum(1)<.5).sum(1)+1,effective=np.exp(ent[:,j]),change=delta[:,j])))
    samples=[]
    if sd==17 and d in ('C_C','AB_C'):
        aapl=np.flatnonzero(b.p.t['symbol']=='AAPL')[0]
        j=np.flatnonzero(pp.keys==aapl)[0]
        traded=compose(b,z,c)
        inds=np.flatnonzero(v[j])
        r=rankdata(np.where(b.v,-traded,np.nan),axis=1,nan_policy='omit')
        for i,branch in enumerate(['level','detail']):
            aa=probs[j,:,i]@base
            vals=aa@np.arange(1,121)
            frame=pd.DataFrame(dict(phase=part,direction=d,seed=sd,origin=pp.days,endpoint=b.p.d[days-5],date=b.p.d[days+1],branch=branch,
               mean_d=vals,median_d=(aa.cumsum(1)<.5).sum(1)+1,mass_short=aa[:,:16].sum(1),mass_mid=aa[:,16:48].sum(1),mass_long=aa[:,48:].sum(1),
               alpha=alpha,level=u[:,aapl,0],detail=u[:,aapl,1],stock=z[:,aapl],response=c['response'][:,aapl],act=c['act'][:,aapl],
               score=traded[:,aapl],rank=r[:,aapl],n=count))
            samples.append(frame.iloc[inds])
            if part=='year':
                pos=np.flatnonzero(pp.days=='2026-06-23')[0]
                write([dict(d=dd,weight=aa[pos,dd-1]) for dd in range(1,121)],OUT/f'AAPL_20260623_{d}_{branch}.csv')
    return rec,samples
def one(k):
    b,ps=pair(k);n=ps[0][0].n
    labels={tag:{h:label_rank(book.p,book.days,book,h) for h in [1,5,20]} for tag,(book,_,_) in zip(['year','second'],ps)}
    primary=np.load(VIZ/f'live_{k}.npz');row=[];samples=[];records=[]
    signals={};nets={};times=[];summaries=[];ti=time.perf_counter()
    pm=parameters(b)
    xtra=[panel(k,ph,False) for ph in ['year','ext']]
    def evaluate(di,sd,nm,z,policy):
        u=b.fast(z,pm[policy])
        tag=f'{di}__{sd}__{nm}__{policy}'
        if nm=='main':
            real=primary[f'{di}_{sd}_{policy}']
            assert abs(real-u[:,0]).max()<1e-7
        out=[]
        fresh=b.fast(z,pm[policy],start=n)
        for phase,sl in periods_for(n).items():
            result=metrics(u[sl],b.market[sl])
            info={}
            if phase!='full' and policy=='flat' and nm in ('main','uniform','rawlag','zero','price','raw20','fixed_energy','fixed','dual_direct','fsde_E','no_attention'):
                info=inspect_signal(z[sl],labels[phase])
            out.append(dict(pool=k,direction=di,seed=sd,model=nm,phase=phase,policy=policy,**result,**info))
        out.append(dict(pool=k,direction=di,seed=sd,model=nm,phase='reset',policy=policy,**metrics(fresh,b.market[n:])))
        return out,tag,u[:,0].copy()
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending=[]
        def reduce(task):
            a,tag,path=task.result();row.extend(a);nets[tag]=path
        def submit(di,sd,nm,z,policies=['flat']):
            for pp in policies:
                pending.append(workers.submit(evaluate,di,sd,nm,z,pp))
                if len(pending)>10:reduce(pending.pop(0))
        for nm in SIMPLE_EXT:
            z=np.concatenate([compose(book,c[nm],c) for book,pp,c in ps])
            submit('fixed_'+k,0,nm,z,MAIN_KEYS if nm in ['rawlag','raw20','zero','fixed'] else ['flat'])
        submit('fixed_'+k,0,'nothing',np.zeros(b.shape),MAIN_KEYS)
        submit('fixed_'+k,0,'equal_d',np.concatenate([compose(book,fixed(pp,book)['uniform'],c) for book,pp,c in ps]))
        for di in DIRS:
            if di[-1]!=k:continue
            src=di.split('_')[0]
            for sd in SEEDS:
                net=frozen_gate(src,sd)
                pair_score=defaultdict(list)
                for tag,(book,pp,c),sp in zip(['year','second'],ps,xtra):
                    s=router_state(pp,book,net)
                    for nm in MODES_EXT:
                        if nm in LOCAL and (src!=k or sd!=17):continue
                        if nm=='random' and src!=k:continue
                        if nm in RETRAIN:
                            alt=net_for('year',src,sd,nm)
                            price_signal=energy_score(router_state(pp,book,alt),nm)
                        elif nm=='main':
                            price_signal,u,w=energy_score(s,nm,True)
                            tr,ex=route_stats(book,pp,c,price_signal,u,w,di,sd,s.a.item(),tag)
                            records.extend(tr);samples.extend(ex)
                            pair_score['price'].append(price_signal)
                            pair_score['no_act'].append(book.z(price_signal+c['response']))
                            pair_score['no_beta'].append(book.z(price_signal+.5*c['act']))
                            pair_score['no_peer'].append(book.z(price_signal+c['defence']+.5*c['act']))
                            pair_score['no_down'].append(book.z(price_signal+c['peer']+.5*c['act']))
                            pair_score['negative_beta'].append(book.z(price_signal-c['response']+.5*c['act']))
                            pair_score['mild'].append(book.z(price_signal+.5*c['response']+.5*c['act']))
                            pair_score['dual_direct'].append(book.z(dual_parts(pp,book,net,'full')+c['response']))
                            pair_score['calm'].append(compose(book,dual_parts(pp,book,net,'calm'),c))
                        else:price_signal=energy_score(s,nm)
                        pair_score[nm].append(compose(book,price_signal,c))
                    for nm in ('A','B','C','D','E','N','F','R'):
                        f=restore(pathof('year',src,nm,sd,4),nm)
                        z0=direct(process_preds(prediction(f,sp,book)[0],book),book)
                        pair_score['fsde_'+nm].append(z0)
                    del s
                for nm,vals in pair_score.items():
                    policies=MAIN_KEYS if nm in ('main','uniform','fixed_energy','calm','price') else ['flat','original'] if nm.startswith('fsde_') else ['flat']
                    z=np.concatenate(vals)
                    submit('fixed_'+k if nm in LOCAL else di,0 if nm in LOCAL else sd,nm,z,policies)
                    if nm=='main':
                        # Save only a quantized copy for exploratory development. Final reports use full precision.
                        signals['stock_'+di+'_'+str(sd)]=np.concatenate(pair_score['price']).astype('f4')
                log('follow',di,sd,round(time.perf_counter()-ti,1))
        for task in pending:reduce(task)
    primary.close()
    t=pd.DataFrame(row)
    assert not t.duplicated(['direction','seed','model','policy','phase']).any()
    write(t,VIZ/f'follow_{k}.csv.gz')
    save(VIZ/f'follow_{k}.npz',**nets)
    save(VIZ/f'price_{k}.npz',**signals)
    write(pd.concat(records,ignore_index=True),VIZ/f'follow_{k}_trace.csv.gz')
    if len(samples):write(pd.concat(samples,ignore_index=True),OUT/'AAPL_daily.csv.gz')
    log(k,len(t),round(time.perf_counter()-ti,2))
    dump(dict(n=len(t),model=sha(OUT/'primary_lock.json'),code=sha(Path(__file__))),VIZ/f'follow_{k}.json')
def go():
    check()
    for k in POOLS:
        info=VIZ/f'follow_{k}.json'
        if not info.exists():one(k);gc.collect()
        else:assert json.loads(info.read_text())['code']==sha(Path(__file__))
    t=pd.concat([pd.read_csv(VIZ/f'follow_{k}.csv.gz') for k in POOLS],ignore_index=True)
    trace=pd.concat([pd.read_csv(VIZ/f'follow_{k}_trace.csv.gz') for k in POOLS],ignore_index=True)
    expected=pd.read_csv(OUT/'round1_year_seeds.csv.gz').query('readout=="direct"')
    expected['model']='fsde_'+expected.arm
    v=t[(t.phase=='year')&(t.policy=='original')].merge(expected,on=['direction','model','seed'],suffixes=('','_prev'))
    assert len(v)==len(expected)==264
    assert abs(v.ar-v.ar_prev).max()<1.e-5
    write(t,OUT/'continuous_controls.csv.gz')
    grp=t.groupby(['phase','policy','pool','model'],as_index=False).mean(numeric_only=True)
    write(grp,OUT/'continuous_pools.csv.gz')
    ids=['phase','branch','direction','seed']
    q=trace.groupby(ids,as_index=False)[['alpha','age','half','recent20','mean_d','stock_sd','mass_short','mass_mid','mass_long','median_d','effective','change']].mean()
    q['sd_time']=trace.groupby(ids,as_index=False).mean_d.std().mean_d
    write(q,OUT/'frequency_summary.csv')
    t=trace.groupby(['direction','branch','origin','date','endpoint','phase'],as_index=False)[['mean_d','mass_short','mass_mid','mass_long','stock_sd']].mean()
    t[['mean_d','mass_short','mass_mid','mass_long','stock_sd']]=t[['mean_d','mass_short','mass_mid','mass_long','stock_sd']].round(6)
    write(t,OUT/'frequency_daily.csv.gz')
    print(grp[grp.policy=='flat'].pivot(index='model',columns=['phase','pool'],values='sr').round(3).to_string())
    log('verified all annual A-E paths',len(v),'max error',abs(v.ar-v.ar_prev).max())
if __name__=='__main__':go()
