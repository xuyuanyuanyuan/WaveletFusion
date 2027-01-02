"""Final price-volume ablation. All delayed returns are assigned to their open exit date."""
from feedback_detail import *
from history_fit import panel_long
from datetime import datetime,timezone
def selected():
    a=dict(mode='endpoint',how='rank',h=5,w=42,style='positive',rate=-.25,ratio=.75)
    return {k:a[k] for k in ['h','mode','how','w','style','ratio','rate']}
def config_signature(spec):
    return spec['mode'],spec['how'],int(spec['w']),spec['style']
def freeze_update():
    check();check_gate();choose()
    t=OUT/'update_lock.json'
    utc=json.loads(t.read_text())['utc'] if t.exists() else datetime.now(timezone.utc).isoformat()
    info=dict(utc=utc,spec=selected(),prior=sha(OUT/'speed_lock.json'),old=sha(OUT/'feedback_search.csv.gz'),
              new=sha(OUT/'pricevol_search.csv.gz'),code={k:sha(ROOT/k) for k in ['feedback.py','feedback_detail.py','update_model.py','feedback.md','feedback_detail.md']},
              notes='Post-hoc using year and full. No D performance, no tuning with historic scores. Same configuration in every account.')
    prev=json.loads(t.read_text())
    assert prev['code']['update_model.py']==sha(ROOT/'update_model_v1.py')
    assert prev['spec']==info['spec'] and prev['old']==info['old'] and prev['new']==info['new']
    assert all(sha(ROOT/k)==v for k,v in prev['code'].items() if k!='update_model.py')
    info.update(previous=sha(t),bugfix='Use four placeholder controls for the unused residual branch. Prior run stopped before account computation. Rank does not depend on controls.')
    second=OUT/'update_lock_v2.json'
    info['utc']=json.loads(second.read_text())['utc'] if second.exists() else datetime.now(timezone.utc).isoformat()
    lock('update_lock_v2',info)
def corrected(c,b,source,adj,spec,mode='main'):
    z=blend_rule(b,adj,source,spec['rate'])
    bg=None
    if mode=='no_peer':bg=b.z(c['defence']+.5*c['long_down'])
    if mode=='no_context':return z
    if mode=='no_update':z=source
    return blended(b,c,z,mode,background=bg)
def lightweight(p,b,use_old=False):
    # Minimal channel set to transfer to a new universe. Validate against the original code in the three markets.
    start=max(340,b.days[0]-WARM)
    pad=b.days[0]-start
    assert pad>=121
    d=np.arange(start,b.days[-1]+1);assert np.array_equal(d[pad:],b.days)
    pp=panel_long(p,d)
    x=pp.x[:,MEM-1:]
    def Z(a):return torch_z(a,pp.valid).transpose(0,1).contiguous().cpu().numpy()
    v=p.t['valid'][d][:,pp.keys]
    return NS(d=d,valid=v,keys=pp.keys,channels=dict(I=Z(x[...,3]),F=Z(x[...,0]*x[...,4].tanh())),ctrl=np.zeros(v.shape+(4,)),w=pad,bookday=b.days)
def components_now(b,t,spec,shock=None):
    res=responses(b.p,t,int(spec['h']),shock)
    q=tuned_series(b,t,res,config_signature(spec))
    return q,res
def state_trace(b,t,spec,res,combo):
    records=[]
    for ch in 'IF':
        w=history(t,res[spec['how'],ch],int(spec['w']))
        if spec['style']=='soft':a=softmax(2.5*w,axis=1)
        elif spec['style']=='abs':a=abs(w)
        elif spec['style']=='positive':a=w.clip(0.)
        elif spec['style']=='strict':a=np.sign(w)
        elif spec['style']=='center':a=w-w.mean(-1,keepdims=True)
        elif spec['style']=='slope':a=w
        elif spec['style']=='avg':a=np.ones_like(w)
        else:raise ValueError(spec)
        mag=abs(a)@basis()
        den=mag.sum(1).clip(1.e-10)
        avg=mag@np.arange(1,121)/den
        for i,d in enumerate(b.days):
            records.append(dict(pool=b.k,channel=ch,signal=b.p.d[d],source=b.p.d[d-int(spec['h'])-1],
                      exit=b.p.d[d],trade=b.p.d[d+1],width=avg[i],active=(abs(a[i])>0).sum(),negative=(a[i]<0).sum(),
                      mass=den[i],**{f'w_{j+1}':p for j,p in enumerate(a[i])}))
    return records
def updated_signals(b,spec,validate=False):
    t=lightweight(b.p,b)
    q,res=components_now(b,t,spec)
    combo=pair_z(b,q,spec['ratio'])
    adv=state_trace(b,t,spec,res,combo)
    proof=[]
    if validate:
        t0=bank_data(b.p,b.days)
        g,_=components_now(b,t0,spec)
        err=max(abs(q[k]-g[k]).max() for k in 'IF')
        assert err<1.e-6 and spec['how']!='resid',err
        del t0
        for d in [0,b.n//2,b.n-28]:
            cut=b.days[d]
            q1,_=components_now(b,t,spec,cut)
            a=pair_z(b,q1,spec['ratio'])
            eps=abs(a[:d+1]-combo[:d+1]).max();effect=abs(a[d+1:]-combo[d+1:]).max()
            assert eps<1.e-8
            ix=np.flatnonzero((abs(a-combo)>1.e-7).any(1))
            proof.append(dict(pool=b.k,first=b.p.d[b.days[0]],cut=b.p.d[cut],h=spec['h'],last_label=b.p.d[cut-int(spec['h'])-1],
                first_effect=b.p.d[b.days[ix[0]]] if len(ix) else '',future=effect,unchanged=eps,repr_err=err))
    avg=tuned_series(b,t,res,(spec['mode'],spec['how'],int(spec['w']),'avg'))
    direct=pair_z(b,avg,spec['ratio'])
    old=dict(h=5,mode='endpoint',how='rank',w=42,style='slope',rate=-.2,ratio=.5)
    old_q,_=components_now(b,t,old)
    return dict(main=combo,price=q['I'],volume=q['F'],frozen=direct,old=pair_z(b,old_q,.5)),adv,proof
