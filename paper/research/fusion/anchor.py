"""Restore the exact explicit Q-factors101 control and time-gated text overlay.
Only the current and matured histories in the existing baseline are used for scores.
"""
from bridge import *
from fj_inputs import make_x,SPLIT
from scipy.stats import rankdata
delay=funcs('fj_model','delayed')
ex=funcs('pure_premia','construct solve')
mo=funcs('modulation','us estimate relative correction',f=delay,normalized=ops.normalized,construct=ex.construct,TRAIN={},ANCHOR='Q-anchor')
def base_scores(p,through=None,check=True):
    t0=time.perf_counter()
    start=int(p.d.searchsorted(SPLIT))
    dt=NS(p=p,start=start,lo=start-20)
    lab=p.labels(20)
    all_days=np.arange(start,p.n)
    trn=[trend.trend_at(p.t,i,p.ids[i],-np.ones(len(p.ids[i])))[0] for i in all_days]
    if check:ph=pd.read_csv(RD/'pure_probes.csv').set_index(['direction','model','seed'])
    cols=[trn]
    days=dates(p,'full')
    test=[NS(i=i) for i in days]
    for m in ('input60','factors101'):
        if m=='input60':dt.x,_,_=make_x(p)
        e=ex.construct(dt,m,0)
        if m=='input60':del dt.x
        b,o=ex.solve(e,lab)['rank']
        a=mo.estimate(b,o,np.ones((len(b),1)))
        z=[ops.normalized(e.x[e.off[h]:e.off[h+1]]@a[h]) for h in range(len(b))]
        tag='P-'+m+'-rank-time'
        digest=ops.checksum([z[i-start] for i in days])
        if check:assert ph.loc['fixed_'+p.key,tag,0]['hash']==digest,(tag,digest)
        cols.append([q*1e4 for q in z])
        del e
    base=[np.column_stack(tup) for tup in zip(*cols)]
    log(p.key,'restored input60 + factors101',round(time.perf_counter()-t0,2))
    # Run the exact correction with custom evaluation dates, using the same causal estimate.
    full=[NS(i=i) for i in np.arange(start+86,p.n-1)]
    tag,z,rec=mo.correction(dt,full,'fixed_'+p.key,0,'factors101',base,lab,True,False)
    index=full[0].i
    if check:
        ph=pd.read_csv(RD/'modulation_probes.csv').set_index(['direction','model','seed'])
        assert ph.loc['fixed_'+p.key,tag,0]['hash']==ops.checksum([z[i-index] for i in days])
    return np.array([x.i for x in full]),[np.column_stack((base[x.i-start],a*1.e4)) for x,a in zip(full,z)]
def reconstruct(k):
    p=Pool(k)
    a,v=base_scores(p)
    h=headlines(p,a)
    vv=[np.column_stack((u,j if j is not None else np.zeros((len(u),2)))) for u,j in zip(v,h)]
    save(VIZ/f'base_{k}.npz',days=a,offset=np.cumsum([0]+[len(u) for u in v]),x=np.concatenate(vv).astype('f4'))
    days=dates(p,'full')
    loc=a.searchsorted(days)
    z=[v[i][:,3] for i in loc]
    news=[h[i] for i in loc]
    tab=pd.read_csv(RD/'closing_table.csv')
    keys=pd.read_csv(RD/'closing_seeds.csv').set_index(['arm','model','direction','seed'])
    rows=[]
    for arm,j in [('common',None),('text',1),('feedback',0)]:
        scores=z if j is None else news_score(z,news,j)
        df=original(p,days,scores)
        rows.extend(check_book(p,df,'Q-factors101',arm,tab))
        log(k,arm,'max error',max(q['error'] for q in rows[-3:]),'year',round(rows[-3]['ar'],4),round(rows[-3]['sharpe'],4))
    return rows
def readbase(p,days):
    with np.load(VIZ/f'base_{p.key}.npz') as f:
        a=f['days'];off=f['offset'];x=f['x']
    ix=a.searchsorted(days)
    assert (a[ix]==days).all()
    return [x[off[i]:off[i+1]] for i in ix]
if __name__=='__main__':
    rows=[]
    for k in sys.argv[1:] or POOLS:
        rows.extend(reconstruct(k));gc.collect()
    write(rows,OUT/'anchor_replay.csv')
