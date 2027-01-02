"""Paired retraining on the original three panels, never loading M2 as initialization."""
from local_fit import D, F, R, env, ts, torch, np, SEEDS, DEV, flush, get_panel, batches, Adam, json, statehash, dump, export, save
from extensions import Extended, smooth96, price, branch_history
from bridge import Pool, NS, dates, sha
import math,sys,time
OUT=D/'m2'
OUT.mkdir(exist_ok=True)
MODES=['no_mem','fixed75','no_aux','no_energy','no_A','no_D','no_DtoA','no_AtoD','no_KL','no_Q','no_I']
class Cut(Extended):
    def __init__(self,case):
        super().__init__('M2')
        assert case in MODES+['check']
        self.case=case
        self.keep_A=case!='no_A'
        self.keep_D=case!='no_D'
        self.ad=case not in ('no_A','no_D','no_DtoA')
        self.da=case not in ('no_A','no_D','no_AtoD')
        self.keep_E=case not in ('no_energy','no_D')
        self.keep_I=case not in ('no_A','no_D','no_I')
        if not self.ad:self.a_from_d.requires_grad_(False)
        if not self.da:self.d_from_a.requires_grad_(False)
        if case=='no_aux':self.aux.requires_grad_(False)
        if case in ('fixed75','no_mem'):self.order.requires_grad_(False)
    def alpha(self):
        if self.case=='fixed75':return self.order.new_tensor(.75)
        if self.case=='no_mem':return self.order.new_tensor(0.)
        return super().alpha()
    def memory(self,v):
        return v[:,95:] if self.case=='no_mem' else smooth96(v,self.alpha())
    def mask_input(self,x):
        if self.case in ['no_A','no_D','no_Q','no_I','no_energy']:
            return x*x.new_tensor([self.keep_A,self.keep_D,self.keep_E,self.keep_I,self.case!='no_Q'])
        return x
    def pooled(self,x):
        scale=self.center.expand_as(x[...,0])
        h=self.encoder(torch.cat([x,scale[...,None]],-1))
        now=h[:,95:]
        logits=self.read(torch.cat((now,self.memory(h)),-1)).transpose(-2,-1)+self.global_logits
        a,d=branch_history(x[...,0],x[...,1])
        da=self.a_from_d(a,d,False) if self.ad else torch.zeros_like(logits[:,:,0])
        ad=self.d_from_a(d,a,False) if self.da else torch.zeros_like(logits[:,:,1])
        p=(logits+torch.stack([da,ad],2)).softmax(-1)
        if self.case=='no_aux':return p,None
        pw=p.mean(2) if self.keep_A and self.keep_D else p[:,:,int(not self.keep_A)]
        return p,self.aux((pw.unsqueeze(-1)*now).sum(2)).squeeze(-1)
    def fit_loss(self,x,raw,y,mask):
        if self.case not in ('no_A','no_D','no_KL'):
            return super().fit_loss(self.mask_input(x),raw,y,mask)
        feat,p,aux=self(self.mask_input(x),raw)
        a,d=feat.unbind(-1)
        pred=self.response(torch.stack([a,d,a*d,torch.abs(a-d)],-1))
        fit=(pred-y[:,:,:2]).square().mean(-1)+.020*(aux-y[:,:,2]).square()
        if self.case!='no_KL':
            active=p[:,:,int(not self.keep_A)]
            fit=fit+.002*(active*(active.clamp_min(1e-9)*16).log()).sum(-1)
        return (fit*mask).sum()/mask.sum().clamp_min(1.)
    @torch.no_grad()
    def score(self,pp,sl):
        lg=torch.cat([self.pooled(self.mask_input(x))[0] for x in pp.x.split(10)]).clamp_min(1e-12).log()
        prior=self.global_logits
        diff=(lg-lg.mean(-1,keepdim=True))-(prior-prior.mean(-1,keepdim=True))
        h=self.memory(pp.x[...,2]) if self.keep_E else torch.zeros_like(diff[:,:,0])
        z,raw,_=price(pp,sl,2*h+.5*diff[:,:,0],2*h+.5*diff[:,:,1],True)
        if not self.keep_A or not self.keep_D:
            z=sl.z(raw[:,:,int(not self.keep_A)])
        assert np.isfinite(z).all() and not np.any(z[~sl.v])
        return z
def load_net(k,case,sd):
    path=OUT/f'{k}_{case}_{sd}.npz'
    net=Cut(case).to(DEV)
    with np.load(path) as a:net.load_state_dict({i:torch.from_numpy(a[i]) for i in a.files})
    info=json.loads(path.with_suffix('.json').read_text('utf8'))
    assert statehash(net)==info['hash'] and info['source']==sha(D/'m2_fit.py')
    return net.eval()
def fit(k,pp,case,sd):
    path=OUT/f'{k}_{case}_{sd}.npz'
    if path.exists() and path.with_suffix('.json').exists():return load_net(k,case,sd)
    torch.manual_seed(sd)
    rng=np.random.default_rng(sd)
    net=Cut(case).to(DEV)
    opt=Adam(net,.005,.002)
    init={nm:v.detach().clone() for nm,v in net.named_parameters()}
    norms={nm:0. for nm in init}
    losses=[]
    for epoch in range(4):
        ls=[]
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
            for nm,v in net.named_parameters():
                if not v.requires_grad: assert v.grad is None
                else: norms[nm]=max(norms[nm],float(v.grad.norm()))
            opt.step()
            ls.append(value)
        losses.append(float(np.mean(ls)))
    delta={nm:float((v.detach()-init[nm]).norm()) for nm,v in net.named_parameters()}
    for nm,v in net.named_parameters():
        if v.requires_grad: assert norms[nm]>0 and delta[nm]>0,(case,nm,norms[nm],delta[nm])
        else:assert delta[nm]==0
    assert np.isfinite(losses).all()
    if case=='check':
        with np.load(F/f'{k}_M2_{sd}.npz') as f:
            max_err=max(np.max(np.abs(v.cpu().numpy()-f[n])) for n,v in net.state_dict().items())
            assert max_err < 1.e-5, max_err
            print('matched original fit',k,sd,max_err,flush=True)
    export(net,path)
    dump(dict(pool=k,case=case,seed=sd,train_days=len(pp.days),start=pp.days[0],last=pp.days[-1],exit=pp.exit,
        source=sha(D/'m2_fit.py'),hash=statehash(net),alpha=float(net.alpha().detach()) if case!='no_mem' else None,
        epochs=losses,grad=norms,delta=delta),path.with_suffix('.json'))
    return net.eval()
def run(k,cases):
    t=time.perf_counter()
    print('start',k,cases,DEV,flush=True)
    pp=get_panel(k,'year',True,5)
    end=pp.exit
    print('loaded',k,pp.x.shape,round(time.perf_counter()-t),flush=True)
    fit(k,pp,'check',17)
    for case in cases:
        for sd in SEEDS:
            fit(k,pp,case,sd)
            print('trained',k,case,sd,round(time.perf_counter()-t,1),flush=True)
    del pp
    flush()
    p=Pool(k)
    with np.load(p.p/'tape.npz') as f:p.t['amount']=f['amount']
    days=dates(p,'full')
    assert p.d[days[0]]>end
    out={case:{str(sd):np.zeros((len(days),p.row.shape[1])) for sd in SEEDS} for case in cases}
    for d in [p.step('year'),p.step('ext')]:
        sl=env.Slice(p,d)
        pp=env.panel_long(p,d)
        with np.load(R/f'{k}_M2.npz') as a:
            e=np.max(np.abs(load_net(k,'check',17).score(pp,sl)-a['17'][d-days[0]]))
            print('prediction parity',k,e,flush=True)
            assert e<1.e-5
        for case in cases:
            for sd in SEEDS:
                net=load_net(k,case,sd)
                out[case][str(sd)][d-days[0]]=net.score(pp,sl)
        del pp
        flush()
    for case in cases:
        save(OUT/f'{k}_{case}.npz',signal=p.d[days],trade=p.d[days+1],symbols=p.t['symbol'],**out[case])
    print('finished',k,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(5)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        run(k,sys.argv[2:] or MODES)
        flush()
