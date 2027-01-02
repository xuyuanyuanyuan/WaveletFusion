"""Evaluate the already locked online rule on earlier periods. No parameter changes and no selection."""
from update_model import *
from history_fit import Historical,HistoryBook,weights_at,Slice,freeze
from external_run import context_new
from rolling_run import annual_pieces,getnet
from scipy.signal import lfilter
def rolling_one(p,d):
    b=Slice(p,d)
    spec=selected()
    assert spec==dict(h=5,mode='endpoint',how='rank',w=42,style='positive',ratio=.75,rate=-.25)
    t=lightweight(p,b)
    rec=responses(p,t,5)
    out={key:rec['rank',key] for key in 'IF'}
    return t,out
def trailing(p,parts):
    # Assign delayed outcomes before filtering, and retain the history state over calendar boundaries.
    all_days=np.concatenate(parts)
    start=max(340,all_days[0]-WARM)
    idx=np.arange(start,all_days[-1]+1)
    w=all_days[0]-start
    assert w>=100
    carry={ch:np.zeros((len(idx),16)) for ch in 'IF'}
    arr={ch:np.zeros((len(all_days),p.t['valid'].shape[1])) for ch in 'IF'}
    t0=time.perf_counter()
    for i,d in enumerate(parts):
        t,v=rolling_one(p,d)
        for key in 'IF':
            track=carry[key]
            left=0 if i==0 else t.w
            track[t.d[left:]-start]=v[key][left:]
            if i>0:
                # Check calendar boundary with the overlapping panel, without using earlier dates from the new fit.
                ix=t.d[6:t.w]-start
                assert np.max(abs(track[ix]-v[key][6:t.w]))<2.e-5
            a=2./43.
            q=lfilter([a],[1.,a-1.],track,axis=0)[d-start]
            q=q/np.sqrt((q*q).mean(-1,keepdims=True)+1.e-6)
            y=np.einsum('tnf,tf->tn',t.channels[key][t.w:],q.clip(0.),optimize=True)
            raw=np.zeros((len(d),arr[key].shape[1]));raw[:,t.keys]=y
            arr[key][d-all_days[0]]=standard(raw,p.t['valid'][d],3.)
        del t;gc.collect();torch.cuda.empty_cache()
    return standard(.25*arr['I']+.75*arr['F'],p.t['valid'][all_days])
def run(k,phase):
    if phase=='old':
        p=Historical(k)
        parts=[p.dates(y,y) for y in range(2017,2024)]
        days=np.concatenate(parts)
        pool=[k+'_'+k]
    else:
        p=Pool(k)
        with np.load(p.p/'tape.npz') as f:
            for key in ['industry','amount']:p.t[key]=f[key]
        from chrono import dayset
        names=['24a','24b','val','year','ext']
        parts=[dayset(p,nm) for nm in names]
        days=np.concatenate(parts)
        pool=[di for di in DIRS if di[-1]==k]
    assert np.all(np.diff(days)==1)
    spec=selected();upd=trailing(p,parts)
    log('earlier feedback',k,phase,len(days))
    active=np.flatnonzero(p.t['valid'][days].any(0));items={}
    def store_one(di,sd,nm,d,z):
        key=(di,sd,nm)
        if key not in items:items[key]=np.zeros((len(days),len(active)))
        items[key][d-days[0]]=z[:,active]
    for i,d in enumerate(parts):
        b=Slice(p,d);c=context_new(p,b)
        pp=panel_long(p,d);u=upd[d-days[0]]
        if phase=='old':_,models=weights_at(p,i+2017,d)
        for di in pool:
            src=di.split('_')[0]
            for j,sd in enumerate(SEEDS):
                if phase=='old':net=models[j]
                else:net,_=getnet(names[i],src,sd,pp.days[0])
                st=router_state(pp,b,net);v=energy_score(st)
                store_one(di,sd,'main',d,corrected(c,b,v,u,spec))
                store_one(di,sd,'blend',d,blended(b,c,v))
                if j==0 and src==k:
                    for nm in ('fixed_energy','rawlag','uniform'):
                        x=c[nm] if nm in c else energy_score(st,nm)
                        store_one('fixed_'+k,0,nm,d,corrected(c,b,x,u,spec))
        del b,c,st,pp;gc.collect();torch.cuda.empty_cache()
    b=HistoryBook(p,days) if phase=='old' else Book(p,days,anchors=False)
    g=conditions(b);nets=dict(date=p.d[days+1],market=b.market,gate=g['gate'])
    if phase=='old':
        keys={'old':slice(None)}|{str(i+2017):slice(d[0]-days[0],d[-1]-days[0]+1) for i,d in enumerate(parts)}
        path=VIZ/f'oldblend_{k}.npz'
    else:
        n=sum(map(len,parts[:3]));ny=n+len(parts[3])
        keys={'early':slice(n),'from24':slice(None),'late':slice(n,None),'year':slice(n,ny),'second':slice(ny,None)}
        path=VIZ/f'earlyblend_{k}.npz'
    rows=[]
    with np.load(path) as ref:
        assert np.array_equal(ref['gate'],g['gate'])
        for (di,sd,nm),score in items.items():
            z=np.zeros(b.shape);z[:,active]=score
            x,pm=allocation(b,z,g)
            a=b.fast(x,pm)
            if nm=='blend':
                prev=ref[f'main__{sd}'] if phase=='old' else ref[f'{di}__{sd}__main']
                assert abs(prev-a[:,0]).max()<1.e-7
                continue
            nets[f'{di}__{sd}__{nm}']=a[:,0].copy()
            stale=np.zeros(len(days));err=np.nan
            if phase=='early':
                df,h=b.exact(x,pm,detail=True)
                err=abs(df.net-a[:,0]).max()
                assert err<1.e-7
                stale=(h*((~p.t['live'][days+1])&(~p.t['member'][days+1]))).sum(1)
            records=[('main',a)]
            if phase=='old' and nm=='main':records.append(('missing5',b.missing_cost(x,pm)))
            for tag,v in records:
                for label,sl in keys.items():
                    rows.append(dict(pool=k,direction=di,seed=sd,variant=nm,case=tag,period=label,days=len(v[sl]),
                        error=err,stale=stale[sl].max(),**metrics(v[sl],b.market[sl])))
    save(VIZ/f'upd_{phase}_{k}.npz',**nets)
    write(rows,VIZ/f'upd_{phase}_{k}.csv.gz')
    log('verified old paths',k,phase)
if __name__=='__main__':
    freeze();freeze_update()
    lock('update_backtest',dict(fixed=sha(OUT/'update_lock_v2.json'),source=sha(ROOT/'update_long.py'),scope='Locked post hoc backcast. Same outcomes already observed for the previous version.'))
    res=[]
    for period in ['old','early']:
        for k in POOLS:
            f=VIZ/f'upd_{period}_{k}.csv.gz'
            if not f.exists():run(k,period);gc.collect();torch.cuda.empty_cache()
            res.append(pd.read_csv(f,dtype={'period':str}))
    x=pd.concat(res);write(x,OUT/'updated_history.csv.gz')
    print(x.query("variant=='main' and case=='main' and period in ['old','early','from24','late']").groupby(['period','pool'])[['ar','sr','mdd']].mean().round(3).to_string())
