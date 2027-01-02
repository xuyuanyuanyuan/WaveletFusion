"""Full factorial attribution. This does not refit or choose a model."""
from update_model import *
from follow import label_rank
from itertools import permutations,product
from datetime import datetime,timezone
import math
def make_labels(b,c,sl,h):
    p=b.p;d=b.days[sl]
    class Temp:pass
    proof=Temp();proof.v=b.v[sl]
    ok,y,x=label_rank(p,d,proof,h)
    vv=np.sqrt(rolling(p.t['ret'].clip(-.3,.3)**2,120)[d])
    fields=np.stack([c[k][sl] for k in ('rawlag','act','defence','long_down','peer')]+[b.beta[sl],vv],-1)
    u=rankdata(np.where(ok[:,:,None],fields,np.nan),axis=1,nan_policy='omit')
    u=standard(u,ok)
    uu=u.transpose(0,2,1)@u
    inv=np.linalg.pinv(uu,hermitian=True,rcond=1.e-11)
    uy=(u.transpose(0,2,1)@y[...,None])
    sub=standard(y-(u@(inv@uy))[:,:,0],ok)
    def score(z):
        r=rankdata(np.where(ok,z[sl],np.nan),axis=1,nan_policy='omit')
        a=standard(r,ok)
        adj=standard(a-(u@(inv@(u.transpose(0,2,1)@a[...,None])))[:,:,0],ok)
        n=ok.sum(1)
        mask=n>50
        ic=(a*y).sum(1)/n.clip(1)
        pac=(adj*sub).sum(1)/n.clip(1)
        return np.stack([ic[mask],pac[mask]],1)
    return score
def panel_run(k):
    b,ps=prep(k);n=ps[0][0].n;g=conditions(b);c=panel_context(ps);spec=selected()
    u=updated_signals(b,spec)[0]['main']
    labels={(ph,h):make_labels(b,c,sl,h) for ph,sl in periods_for(n).items() if ph!='full' for h in [5,20]}
    recorded=pd.read_csv(OUT/'updated_metrics.csv.gz')
    recorded=recorded[recorded.pool==k].set_index(['direction','seed','variant','policy','phase'])
    raw=c['rawlag'];out=[]
    paths=dict(date=b.p.d[b.days+1],market=b.market,wave_gate=g['gate'],simple_gate=g['off'],year=n)
    pairs={};diags={}
    def measure(di,sd,x,y,stock):
        # Using stock=rawlag twice is algebraically equivalent to using it once after Z. Skip the second use for x=y=0.
        if y:sel=corrected(c,b,stock,u,spec)
        else:sel=blended(b,c,stock,'main' if x else 'rawlag')
        for j,rule in enumerate(('off','switch','flat')):
            if rule=='flat':used,par=sel,b.param(1.,12.)
            else:used,par=allocation(b,sel,g,rule)
            path=b.fast(used,par);ctrl=None
            if j==1:ctrl=['rawlag_only','rawlag','no_update','main'][x*2+y]
            if x*y and j!=1:ctrl='main'
            key=(di,sd,x,y,j)
            paths[f'{di}__{sd}__{x}{y}{j}']=path[:,0].copy()
            for ph,sl in periods_for(n).items():
                rec=dict(pool=k,direction=di,seed=sd,stock=x,feedback=y,market=j,phase=ph,**metrics(path[sl],b.market[sl]))
                if ph!='full':
                    for h in [5,20]:
                        ic=labels[ph,h](used)
                        rec['ri'+str(h)],rec['partial'+str(h)]=ic.mean(0)
                        diags[f'{di}__{sd}__{x}{y}{j}__{ph}__{h}']=ic
                if ctrl:
                    v=recorded.loc[(di,sd,ctrl,rule,ph)]
                    cols=['ar','sr','total']
                    if rule=='switch' and ph!='full' and np.isfinite(v.ri5):cols+=['ri5','ri20']
                    delta=max(abs(v[cc]-rec[cc]) for cc in cols)
                    assert delta<1.e-6,(key,ph,delta)
                out.append(rec)
    for y in [0,1]:measure('fixed_'+k,0,0,y,raw)
    for di in DIRS:
        if di[-1]!=k:continue
        for sd in SEEDS:
            st=stock_only(ps,di.split('_')[0],sd)
            for y in (0,1):measure(di,sd,1,y,st)
        log('factorial',di,len(out))
    save(VIZ/f'split_{k}.npz',**paths)
    save(VIZ/f'ranks_{k}.npz',**{nm:x.astype('f4') for nm,x in diags.items()})
    write(out,VIZ/f'split_{k}.csv.gz')
def attribute(df):
    out=[]
    for di in DIRS:
        k=di[-1]
        a=df[df.direction.isin(['fixed_'+k,di])]
        for ph,x in a.groupby('phase'):
            v=x.groupby(['stock','feedback','market'])[['ar','sr','total']].mean()
            assert len(v)==12
            vals={idx:r.values for idx,r in v.iterrows()}
            shape=np.zeros((3,3))
            for perm in permutations(range(3)):
                start=[0]*3
                for i in perm:
                    before=vals[tuple(start)]
                    start[i]=1
                    shape[i]+=(vals[tuple(start)]-before)/6
            diff=vals[1,1,1]-vals[0,0,0]
            assert np.max(abs(shape.sum(0)-diff))<1.e-8
            for nm,q in zip(('stock','feedback','market','change','baseline','main','flat','price_no_feedback','no_price'),list(shape)+[diff,vals[0,0,0],vals[1,1,1],vals[1,1,2],vals[1,0,1],vals[0,1,1]]):
                out.append(dict(direction=di,pool=k,phase=ph,item=nm,ar=q[0],sr=q[1],total=q[2]))
    return pd.DataFrame(out)
if __name__=='__main__':
    freeze_update()
    lock('factorial_plan',dict(model=sha(OUT/'update_lock_v2.json'),protocol=sha(ROOT/'factorial.md'),code=sha(ROOT/'factorial.py'),purpose='Attribution only. No selection.'))
    frames=[]
    for k in POOLS:
        dest=VIZ/f'split_{k}.csv.gz'
        if not dest.exists():panel_run(k);gc.collect();torch.cuda.empty_cache()
        frames.append(pd.read_csv(dest))
    total=pd.concat(frames,ignore_index=True)
    write(total,OUT/'factorial.csv.gz')
    scores=attribute(total);write(scores,OUT/'effects.csv.gz')
    for ph in ['year','full','second']:
        u=scores[scores.phase==ph]
        print(ph,u.groupby(['item','pool'])['total' if ph=='second' else 'ar'].mean().unstack().round(3).to_string())
    print(total.query("stock==1 and feedback==1 and market==1").groupby(['phase','pool'])[['ri5','ri20','partial5','partial20']].mean().round(4).to_string())
