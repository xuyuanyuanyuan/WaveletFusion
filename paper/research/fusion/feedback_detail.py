from feedback import *
def tuned_series(b,t,res,signature):
    mode,tag,span,how=signature
    q={}
    for ch in 'IF':
        h=history(t,res[tag,ch],span)
        if how=='avg':a=np.ones_like(h)
        elif how=='soft':a=softmax(2.5*h,axis=1)
        elif how=='slope':a=h
        elif how=='strict':a=np.sign(h)
        elif how=='positive':a=h.clip(0)
        elif how=='abs':a=abs(h)
        elif how=='center':a=h-h.mean(-1,keepdims=True)
        else:raise ValueError(how)
        if mode=='trailing':
            u=t.channels[ch]
            u=.5*u[t.w:]+.5*rolling(u,5)[t.w:]
        else:u=t.channels[ch][t.w:]
        q[ch]=pool(b,t,np.einsum('tnf,tf->tn',u,a,optimize=True))
    return q
def pair_z(b,q,ratio):
    return b.z(q['I']*(1.-ratio)+q['F']*ratio)
def combinations():
    for h in (5,20):
        for metric in ('rank','returnz'):
            for lag in (12,42,120):
                for mode in ('endpoint','trailing'):
                    for how in ('slope','soft','strict','abs','center','positive'):
                        yield h,mode,metric,lag,how
    for mode in ('endpoint','trailing'):yield 5,mode,'rank',42,'avg'
def screen_details(k):
    b,ps=prep(k);c=panel_context(ps);g=conditions(b);n=ps[0][0].n
    stock=np.mean([stock_only(ps,k,sd) for sd in SEEDS],0)
    bg=addenda(b,c)
    del ps;gc.collect()
    t=bank_data(b.p,b.days)
    inputs={h:responses(b.p,t,h) for h in (5,20)}
    ti=time.perf_counter()
    def run(conf):
        h,mode,how,w,sty=conf
        row=[]
        q=tuned_series(b,t,inputs[h],conf[1:])
        for ratio in [0.,.25,.5,.75,1.]:
            upd=pair_z(b,q,ratio)
            for u in [-.10,-.15,-.20,-.25,-.30,-.35,-.4,.2]:
                z=blended(b,c,blend_rule(b,upd,stock,u),background=bg)
                s,pm=allocation(b,z,g)
                meta=dict(pool=k,h=h,mode=mode,how=how,w=w,style=sty,ratio=ratio,rate=u)
                row.append(observed_path(b,s,pm,n,meta))
        return row
    with ThreadPoolExecutor(max_workers=5) as ex:
        work=[];rows=[]
        for i,cf in enumerate(combinations()):
            work.append(ex.submit(run,cf))
            if len(work)>=10:rows.extend(work.pop(0).result())
            if i and i%40==0:log('separate',k,i*40,round(time.perf_counter()-ti,1))
        for task in work:rows.extend(task.result())
    return pd.DataFrame(rows)
if __name__=='__main__':
    check();check_gate();choose()
    q=[]
    for k in POOLS:
        f=VIZ/f'pricevol_{k}.csv.gz'
        if not f.exists():write(screen_details(k),f)
        q.append(pd.read_csv(f));gc.collect();torch.cuda.empty_cache()
    aggregate(pd.concat(q),'pricevol',['h','mode','how','w','style','ratio','rate'])
