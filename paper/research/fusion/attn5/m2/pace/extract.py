"""Trace original M2 at t-5 and isolate the final signed D readout with A held fixed."""
from pathlib import Path
import sys,time
H=Path(__file__).resolve().parent
M=H.parent
W=M.parent
sys.path.insert(0,str(W))
from local_fit import env, R, F, SEEDS, torch, DEV, np, json, sha, save, dump, statehash, flush
from backtest import inputs
from extensions import Extended, smooth96, price
from router import basis, routes, torch_z
from bridge import ar
@torch.no_grad()
def build(k):
    start=time.perf_counter()
    b,_,parts,_=env.market(k,'strict')
    p=b.p
    train=p.train('year',20)
    assert p.d[train[-1]]=='2025-05-28' and p.d[train[-1]+21]<='2025-06-27'
    c,adj=inputs(k,b,parts)
    gate=env.conditions(b)
    meta={'pool':k,'source':sha(Path(__file__)),'tape':sha(p.p/'tape.npz'),'dates':len(b.days),'first':str(p.d[b.days[0]]),'last':str(p.d[b.days[-1]]),'fits':[]}
    basis_d=basis()@np.arange(1,121)
    tick=np.array([np.argmin(abs(basis_d-u)) for u in [5,10,30]])
    print(k,'bands',tick+1,basis_d[tick],flush=True)
    pp=env.panel_long(p,b.days)
    def dense(x):
        w=np.zeros(b.shape)
        w[:,pp.keys]=x.cpu().numpy().T
        return w
    q=pp.x[:,95:]
    avg={}
    def add(key,y):
        if key not in avg:avg[key]=np.zeros_like(y,dtype=float)
        avg[key]+=y/len(SEEDS)
    for sd in SEEDS:
        net=Extended('M2').to(DEV)
        path=F/f'{k}_M2_{sd}.npz'
        with np.load(path) as w:net.load_state_dict({n:torch.from_numpy(w[n]) for n in w.files})
        assert statehash(net)==json.loads(path.with_suffix('.json').read_text('utf8'))['hash']
        net.eval()
        probs=torch.cat([net.pooled(x)[0] for x in pp.x.split(10)]).clamp_min(1e-12).log()
        center=lambda x:x-x.mean(-1,keepdim=True)
        delta=center(probs)-center(net.global_logits)
        hist=smooth96(pp.x[...,2],net.alpha())
        z,raw,w=price(pp,b,2*hist+.5*delta[:,:,0],2*hist+.5*delta[:,:,1],True)
        with np.load(R/f'{k}_M2.npz') as saved:
            err=float(np.max(abs(z-saved[str(sd)])))
            assert err<4.e-5
            meta['fits'].append(dict(seed=sd,max_error=err,weight=sha(path)))
        A=raw[:,:,0];D=raw[:,:,1]
        rawD=(q[...,1]*w[:,:,1]).sum(-1)
        add('unscaledD',dense(rawD))
        add('fusedD',b.z(D))
        add('Aonly',b.z(A))
        add('match',z)
        add('flipD',b.z(A-D))
        add('uniformD',b.z(A+dense(torch_z(q[...,1].mean(-1),pp.valid))))
        for h,j in zip([10,20,60],tick):
            add('Donly'+str(h),b.z(A+dense(torch_z(q[...,1][:,:,int(j)],pp.valid))))
        add('Dhalf',dense((w[:,:,1]*torch.tensor(basis_d,device=DEV)).sum(-1)))
        del raw,w,hist,probs,delta
    for key in avg:
        if key not in ['unscaledD','Dhalf']:avg[key]=b.z(avg[key])
    with np.load(M/f'{k}_trace.npz') as st:
        for new,old in [('match','match'),('fusedD','read_D'),('Aonly','read_A')]:
            np.testing.assert_allclose(avg[new],st[old],rtol=1.e-6,atol=1.e-6)
    # Independently check that no changes after t-5 can affect raw features through day t.
    check=int(b.days[len(b.days)//2])
    span=np.arange(check-2,check+2)
    sample=env.panel_long(p,span)
    orig=p.t['ret']
    p.t['ret']=orig.copy()
    p.t['ret'][check-4:]*=-1
    verify=env.panel_long(p,span)
    p.t['ret']=orig
    a=sample.x[:,95:]
    v=verify.x[:,95:]
    assert torch.equal(a[:,:3],v[:,:3]) and float((a[:,3]-v[:,3]).abs().max())>0
    meta['lag_check']=str(p.d[check])
    del sample,verify,a,v,q,pp
    flush()
    def get(src,m):
        path=src/f'{k}_{m}.npz'
        with np.load(path) as x:
            np.testing.assert_array_equal(x['signal'],p.d[b.days])
            np.testing.assert_array_equal(x['symbols'],p.t['symbol'])
            return b.z(np.mean([x[str(j)] for j in SEEDS],axis=0))
    out={m:get(R,m) for m in ['M0','M1','M2','M2mean','M2self']}
    out.update({m:get(M,m) for m in ['no_D','no_A','no_mem']})
    out.update(avg)
    out['gate']=gate['gate']
    for h in (5,20):
        out['future'+str(h)]=p.labels(h)[b.days]
        out['fit'+str(h)]=p.labels(h)[train]
    checks={}
    with np.load(M/f'{k}_all.npz') as ref:
        for tag in ['no_D','M1','M2','Aonly','flipD','uniformD','Donly10','Donly20','Donly60','no_mem']:
            z=out[tag]
            signal,pm=env.allocation(b,env.corrected(c,b,z,adj,env.SPEC),gate)
            out['final_'+tag]=signal
            rr=b.fast(signal,pm)[:,0]
            plain=b.fast(z,pm)[:,0]
            assert np.isfinite(rr).all()
            if tag in ref.files:np.testing.assert_allclose(rr,ref[tag],atol=1.e-8,rtol=1.e-8)
            if tag=='M2':np.testing.assert_allclose(plain,ref['direct'],atol=1.e-8,rtol=1.e-8)
            if tag in ['Aonly','flipD','uniformD','Donly20']:
                exact=b.exact(signal,pm)
                assert float(exact.kkt.max())<1.e-8
                np.testing.assert_allclose(rr,exact.net,atol=1.e-8,rtol=1.e-8)
            out['path_'+tag]=rr
            out['plain_'+tag]=plain
            checks[tag]={'year':float(ar(rr)),'direct':float(ar(plain))}
    save(H/f'{k}_frozen.npz',test=b.days,train=train,symbols=p.t['symbol'],signal=p.d[b.days],trade=p.d[b.days+1],basis=basis(),tick=tick,**out)
    meta['accounts']=checks
    meta['frozen']=sha(H/f'{k}_frozen.npz')
    dump(meta,H/f'{k}_source.json')
    print('PASS',k,round(time.perf_counter()-start,2),meta['fits'][0],checks,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        build(k)
        flush()
