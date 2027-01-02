"""Separate supervised target tests for M2. Same split, batches and replays."""
from m2_fit import OUT,D,F,R,env,ts,torch,np,SEEDS,DEV,flush,get_panel,batches,Adam,json,statehash,dump,export,save,Cut,Pool,dates,sha
from bridge import write,ar,sr,mdd,log,POOLS,pd
from backtest import inputs
import time,sys
modes=['without5','without20','without_local']
class TestHead(Cut):
    def __init__(self,mode):
        assert mode in modes+['original']
        super().__init__('check')
        self.mode_id=mode
        if mode=='without_local':
            self.encoder.requires_grad_(False)
            self.read.requires_grad_(False)
            self.aux.requires_grad_(False)
            self.order.requires_grad_(False)
    def alpha(self):
        return self.order.new_tensor(.75) if self.mode_id=='without_local' else super().alpha()
    def pooled(self,x):
        if self.mode_id!='without_local':return super().pooled(x)
        a,d=x[:,76:,:,0],x[:,76:,:,1]
        corr=torch.stack([self.a_from_d(a,d,False),self.d_from_a(d,a,False)],2)
        return (self.global_logits+corr).softmax(-1),None
    def fit_loss(self,x,raw,y,mask):
        feat,p,aux=self(x,raw)
        a,d=feat.unbind(-1)
        pred=self.response(torch.stack([a,d,a*d,torch.abs(a-d)],-1))
        losses=(pred-y[:,:,:2]).square()
        fit=(losses[:,:,1] if self.mode_id=='without5' else losses[:,:,0] if self.mode_id=='without20' else losses.mean(-1))
        if aux is not None:fit=fit+.020*(aux-y[:,:,2]).square()
        fit=fit+.002*(p*(p.clamp_min(1e-9)*16).log()).sum(-1).mean(-1)
        return (fit*mask).sum()/mask.sum().clamp_min(1.)
def make(k,pp,sd,mode):
    dest=OUT/f'{k}_{mode}_{sd}.npz'
    torch.manual_seed(sd)
    rng=np.random.default_rng(sd)
    net=TestHead(mode).to(DEV)
    if dest.exists() and dest.with_suffix('.json').exists():
        rec=json.loads(dest.with_suffix('.json').read_text('utf8'))
        with np.load(dest) as f:net.load_state_dict({key:torch.from_numpy(f[key]) for key in f.files})
        assert rec['hash']==statehash(net) and rec['code']==sha(D/'m2_targets.py')
        return net.eval()
    opt=Adam(net,.005,.002)
    init={n:v.detach().clone() for n,v in net.named_parameters()}
    rgrad=np.zeros(2)
    per_epoch=[]
    for e in range(4):
        cur=[]
        for ids in batches(len(pp.x),rng):
            idx=ts(ids,torch.long)
            opt.zero_grad()
            norm=pp.mask[idx].sum().clamp_min(1.)
            value=0.
            for j in idx.split(10):
                m=pp.mask[j]
                loss=net.fit_loss(pp.x[j],pp.raw[j],pp.y[j],m)*(m.sum()/norm)
                loss.backward()
                value+=float(loss.detach())
            for name,v in net.named_parameters():
                assert v.requires_grad==(v.grad is not None)
            rgrad=np.maximum(rgrad,net.response.weight.grad.norm(dim=1).cpu().numpy())
            opt.step()
            cur.append(value)
        per_epoch.append(float(np.mean(cur)))
    if mode=='without5':assert rgrad[0]==0 and rgrad[1]>0
    elif mode=='without20':assert rgrad[1]==0 and rgrad[0]>0
    else:assert min(rgrad)>0
    for name,v in net.named_parameters():
        assert (float((v.detach()-init[name]).norm())>0)==v.requires_grad
    if mode=='original':
        assert statehash(net)==json.loads((F/f'{k}_M2_{sd}.json').read_text('utf8'))['hash']
        return net.eval()
    export(net,dest)
    dump(dict(pool=k,seed=sd,control=mode,response_grad=rgrad.tolist(),losses=per_epoch,train_days=len(pp.days),
              exit=pp.exit,code=sha(D/'m2_targets.py'),hash=statehash(net),alpha=float(net.alpha().detach())),dest.with_suffix('.json'))
    return net.eval()
def main(k):
    start=time.perf_counter()
    pp=get_panel(k,'year',True,5)
    # Match the original loss on held rows, including all three targets.
    a=TestHead('original').to(DEV)
    x=(pp.x[:5],pp.raw[:5],pp.y[:5],pp.mask[:5])
    with torch.no_grad():
        assert torch.equal(a.fit_loss(*x),super(TestHead,a).fit_loss(*x))
    del a,x
    nets={}
    for mode in modes:
        for sd in SEEDS:
            nets[mode,sd]=make(k,pp,sd,mode)
            print(k,mode,sd,round(time.perf_counter()-start,1),flush=True)
    del pp
    flush()
    b,_,parts,_=env.market(k,'strict')
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    result={m:{str(s):np.zeros_like(b.v,dtype=float) for s in SEEDS} for m in modes}
    for d in parts:
        sl=env.Slice(b.p,d)
        pp=env.panel_long(b.p,d)
        for (m,sd),net in nets.items():
            result[m][str(sd)][d-b.days[0]]=net.score(pp,sl)
        del pp
        flush()
    rows=[]
    paths={}
    for m in modes:
        ss=result[m]
        save(OUT/f'{k}_{m}.npz',trade=b.p.d[b.days+1],signal=b.p.d[b.days],symbols=b.p.t['symbol'],**ss)
        z=b.z(np.mean(list(ss.values()),axis=0))
        signed,pm=env.allocation(b,env.corrected(c,b,z,adj,env.SPEC),g)
        df=b.exact(signed,pm)
        assert df.kkt.max()<1e-8
        ret=df.net.to_numpy()
        np.testing.assert_allclose(ret,b.fast(signed,pm)[:,0],atol=1e-8,rtol=1e-8)
        paths[m]=ret
        row=dict(pool=POOLS[k],case=m,annual=ar(ret),mdd=mdd(ret),sharpe=sr(ret),direct=ar(b.fast(z,b.param(g['gate'],12.))[:,0]))
        for s,x in ss.items():row['seed_'+s]=ar(b.fast(*env.allocation(b,env.corrected(c,b,x,adj,env.SPEC),g))[:,0])
        rows.append(row)
        print(k,m,round(row['annual'],4),flush=True)
    write(rows,OUT/f'{k}_targets.csv')
    save(OUT/f'{k}_targets.npz',trade=b.p.d[b.days+1],**paths)
if __name__=='__main__':
    torch.set_num_threads(5)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        main(k)
        flush()
