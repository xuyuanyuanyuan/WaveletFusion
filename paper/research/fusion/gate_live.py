"""Frozen retrospective portfolio policy. Inputs are closes, membership today and historical benchmark values only."""
from robust import *
from wavebank import wave_pair
def inputs(p,d):
    # No labels, forecasts, industry, future observations, identifiers or event dates enter the switch.
    assert d[0]>=239 and np.all(np.diff(d)==1)
    n=d[-1]+1
    r=p.t['ret'][:n].clip(-.3,.3);valid=p.t['valid'][:n]
    index=p.t['benchmark_tr'][:n]
    br=np.r_[0.,index[1:]/index[:-1]-1.]
    ew=np.where(valid,r,0).sum(1)/valid.sum(1).clip(1)
    m=rolling(br,240)
    beta=(rolling(r*br[:,None],240)-rolling(r,240)*m[:,None])/(rolling(br**2,240)-m*m)[:,None].clip(1.e-8)
    x=standard(beta,valid,3.)
    style=np.r_[0.,(x[:-1]*r[1:]).sum(1)/valid[:-1].sum(1).clip(1)]
    def wave(a):
        c=prefix(np.log1p(a.clip(-.4,.4)))
        s=np.sqrt(rolling(a*a,120)[d].clip(1.e-9))
        return np.mean([np.arcsinh(wave_pair(None,j,d,s,c)[0]) for j in range(1,121)],axis=0)
    def simple(a):
        def z(h):return window(prefix(a),d,h)/np.sqrt(window(prefix(a*a),d,h).clip(1.e-9))
        return .5*(z(60)+z(120))
    def pack(f):
        e,i,z=map(f,(ew,br,style))
        balance=e-np.maximum(i-e,0.)
        return dict(ew=e,idx=i,beta=z,balance=balance,level=np.minimum(balance,z))
    return pack(wave),pack(simple)
def decision(signal,h=.30):
    on=float(signal[0]>=0.)
    out=np.zeros(len(signal))
    for j,x in enumerate(signal):
        if x>h:on=1.
        if x<-h:on=0.
        out[j]=on
    return out
def conditions(b,look=120):
    a=b.days
    d=np.arange(a[0]-look,a[-1]+1)
    x,y=inputs(b.p,d)
    sig=x['level']
    g=decision(sig)
    dct={k:v[look:] for k,v in x.items()}
    dct.update(gate=g[look:],off=decision(y['level'])[look:],cold=decision(sig[look:]),slow=decision(np.minimum(x['balance'],y['beta']))[look:],
            style_only=decision(x['beta'])[look:],breadth_only=decision(x['balance'])[look:],index_only=decision(x['idx'])[look:])
    for h in [15,20,25,28,32,35,40,45]:
        dct['width'+str(h)]=decision(sig,h*.01)[look:]
    assert all(q.shape==(len(a),) and np.isfinite(q).all() for q in dct.values())
    return dct
RULES=['switch','onlybeta','onlysign','off','counter']
def volatility(b):
    r=b.p.t['ret'][:b.days[-1]+1].clip(-.3,.3)
    return b.z(np.log(rolling(r*r,120)[b.days].clip(1.e-8)),3.)
def allocation(b,u,g,rule='switch',vol=None):
    if rule in ('switch','onlybeta','onlysign','counter'):a=g['gate']
    else:a=g[rule]
    v=2.*a-1.
    if rule=='onlybeta':s=u
    elif rule=='counter':
        assert vol is not None
        s=u*a[:,None]-b.z(u+vol)*(1.-a[:,None])
    else:s=v[:,None]*u
    return s,b.param(1. if rule=='onlysign' else a,12.)
def freeze_rule():
    from datetime import datetime, timezone
    f=OUT/'gate_lock.json'
    now=json.loads(f.read_text())['utc'] if f.exists() else datetime.now(timezone.utc).isoformat()
    record=dict(utc=now,condition='breadth_beta',warm=120,h=.30,span=1,anchor='flip',off=0.,on=1.,bp=12.,gamma=.018,
        selection='exploratory. Saw all three reporting windows. Simpler flip, constant penalty, h=.30 after screening the 640 robustness settings, before seeing matched gated competitors or pre-2024 portfolios.',
        score='unchanged primary',primary=sha(OUT/'primary_lock.json'),train='same 15 checkpoints',
        compare=RULES,pre2024='2017-2023 local annual re-fit if available. No later revision based on this history.',
        inputs={k:sha(ROOT/k) for k in ['gate_live.py','switch.py','response.py','regime.py','switch_plus.py','adapt_protocol.md']},
        screen={k:sha(OUT/k) for k in ['switch_search.csv.gz','plus_search.csv.gz']})
    lock('gate_lock',record);log('locked',now)
def check_gate():
    assert_frozen()
    a=json.loads((OUT/'gate_lock.json').read_text())
    assert a['primary']==sha(OUT/'primary_lock.json') and all(sha(ROOT/k)==v for k,v in a['inputs'].items())
    assert all(sha(OUT/k)==v for k,v in a['screen'].items())
if __name__=='__main__':freeze_rule();check_gate()
