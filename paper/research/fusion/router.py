"""Causal overlapping Haar bank with differentiable frequency routing, memory and frozen controls."""
from network import *
from books import Book,pack,standard,record
from wavebank import pastgrp,prefix,rolling,market
from scipy.special import softmax
from concurrent.futures import ThreadPoolExecutor
BANDS=16
WIDTH=120
MEM=96
def basis(k=BANDS,w=WIDTH,spread=.33):
    coord=np.log(np.arange(1,w+1,dtype=float))
    center=np.linspace(0,np.log(w),k)
    logits=-.5*((center[:,None]-coord)/spread)**2
    return softmax(logits,axis=1)
def torch_z(q,v,clip=3.):
    # cross-section is axis zero
    m=v.float()
    if q.ndim==3:m=m[:,:,None]
    count=m.sum(0).clamp_min(1.)
    centered=(q-(q*m).sum(0)/count)*m
    v2=(centered*centered).sum(0)/count
    z=centered/v2.clamp_min(1.e-10).sqrt()
    if clip:z=torch_z(z.clip(-clip,clip),v,None)
    return z
def routes(p,starts,ends,lag=5,device=DEV):
    # Evaluate stock blocks, so every width and time is causal without holding all pairs.
    data=p.t
    names=np.flatnonzero(data['valid'][starts:ends].any(0))
    r=data['ret'][:ends,names].clip(-.3,.3)
    sig=np.sqrt(rolling(r**2,120)).clip(.005,.10)
    act=np.log(np.maximum(data['amount'][:ends,names],1.))
    act=np.where(np.isfinite(act)&data['live'][:ends,names],act,np.nan)
    for j in range(1,len(act)):
        act[j]=np.where(np.isfinite(act[j]),act[j],act[j-1])
    lr=prefix(np.log1p(r))
    lc=prefix(np.nan_to_num(act))
    arr_start=starts-MEM+1
    assert arr_start-lag-2*WIDTH+1>=0
    t=torch.arange(arr_start,ends,device=device)[:,None]+1-lag
    d=torch.arange(1,WIDTH+1,device=device)[None]
    norm=(2.*d).sqrt()
    base=ts(basis().T,device=device)
    blocks=[];plain=[]
    for a in range(0,len(names),48):
        sub=slice(a,a+48)
        c=ts(lr[:,sub].T,torch.float64,device);cs=ts(lc[:,sub].T,torch.float64,device)
        signal=ts(sig[arr_start-lag:ends-lag,sub].T,device=device)
        latest=c[:,t];mid=c[:,t-d];old=c[:,t-2*d]
        s=signal.unsqueeze(-1)
        A=torch.asinh(((latest-old).float()/norm)/s)
        D=torch.asinh(((latest-2*mid+old).float()/norm)/s)
        Q=((cs[:,t]-2*cs[:,t-d]+cs[:,t-2*d]).float()/d).clamp(-4.,4.)
        E=torch.log1p(D.square())
        T=torch.tanh(D)
        b=torch.stack([u@base for u in (A,D,E,A*T,Q)],-1)
        blocks.append(b)
        plain.append(torch.stack([A.mean(-1)*signal,D.mean(-1),signal],-1))
    tokens=torch.cat(blocks)
    level=torch.cat(plain)
    assert torch.isfinite(tokens).all()
    return names,tokens,level
def controls(p,days,names):
    t=p.t
    v=t['valid'][days]
    b=t['benchmark_tr']
    br=np.r_[0.,b[1:]/b[:-1]-1.]
    r=t['ret'].clip(-.3,.3)
    def hedged(h,bear):
        if bear:
            mask=(br[:,None]<0)&t['live']
            c=rolling(mask,h)
            avg=rolling(br[:,None]*mask,h)
            cov=rolling(r*br[:,None]*mask,h)-avg*rolling(r*mask,h)/c.clip(.02)
            var=rolling(br[:,None]**2*mask,h)-avg**2/c.clip(.02)
            return cov[days]/var[days].clip(1.e-8)
        else:
            bm=rolling(br,h)
            cov=rolling(r*br[:,None],h)-rolling(r,h)*bm[:,None]
            return cov[days]/(rolling(br**2,h)-bm**2)[days,None].clip(1.e-8)
    z=lambda x:standard(x,v,3.)
    x=np.log1p(r)
    co=prefix(x)
    two=z(hedged(240,False))
    local=z(pastgrp(two,t['industry'][days],v))
    negative=z(hedged(120,True))
    slow=z(hedged(240,True))
    response=standard(negative+local,v)
    momentum=[z(co[days+1]-co[days+1-h]) for h in [20,60,120,240]]
    cmax=np.maximum.accumulate
    avg=np.sqrt(rolling(r*r,120)[days]).clip(.005,.10)
    beta=z(hedged(60,False))
    data=dict(beta=beta,sector=response,negative=negative,slow=slow,peer=local,raw20=momentum[0],raw60=momentum[1],
        raw120=momentum[2],raw240=momentum[3],raw=standard(momentum[0]+momentum[1],v),
        vol=z(np.log(avg)),beta240=two)
    return {k:f[:,names].T.copy() for k,f in data.items()}
def labels_for(p,days,names,controls,cut):
    v=p.t['valid'][days][:,names]
    ys=[];active=v.copy();res=[]
    for h in [5,20]:
        lab=p.labels(h)[days][:,names].astype(float)
        ok=np.isfinite(lab)&v
        ok[days+h+1>cut]=False
        y=rankdata(np.where(ok,lab,np.nan),axis=1,nan_policy='omit')
        u=standard(y,ok)
        active&=ok
        ys.append(u)
        # Partial out beta and the ex-ante risk score to make the routing objective incremental.
        a=np.stack([controls[n].T for n in ['sector','beta','vol']],-1)
        for j in range(len(days)):
            use=ok[j]
            if use.sum()<64:continue
            mat=a[j,use]
            mat=mat-mat.mean(0)
            w=np.linalg.solve(mat.T@mat+1.e-6*np.eye(3),mat.T@u[j,use])
            u[j,use]-=mat@w
        res.append(standard(u,ok))
    # Five-day relative log variance. All constituent steps use open-to-open returns.
    r=p.t['intraday'][1:-1]*(p.t['overnight'][2:]+p.t['cashadj'][2:])-1.
    m=p.t['live'][1:-1]&p.t['live'][2:]
    d=days[:,None]+np.arange(5)
    assert d.max()<len(r)
    ok=m[d][:,:,names].all(1)&active
    risk=standard(np.log(1.e-6+np.mean(r[d][:,:,names]**2,axis=1)),ok,3.)
    return np.stack([res[0],res[1],risk],-1).transpose(1,0,2),ok.T
def get_panel(k,phase,fit,lag=5,earlier=None):
    p=Pool(k)
    with np.load(p.p/'tape.npz') as io:
        for key in ('amount','industry'):p.t[key]=io[key]
    if fit:
        if earlier is None:earlier={'24a':'2023-12-28','24b':'2024-06-27'}.get(phase)
        if earlier is None:
            days=p.train(phase,20)
            cut=int(p.d.searchsorted(CUT[phase],side='right')-1)
        else:
            cut=int(p.d.searchsorted(earlier,side='right')-1)
            days=np.arange(p.start,cut-20)
        assert days[-1]+21<=cut
    else:
        days=phase if isinstance(phase,np.ndarray) else dates(p,phase)
    assert len(days) and np.all(np.diff(days)==1)
    names,inp,raw=routes(p,days[0],days[-1]+1,lag)
    v=p.t['valid'][days][:,names].T
    ctrl=controls(p,days,names)
    data=NS(key=k,days=p.d[days],idx=days,keys=names,x=inp,raw=raw,valid=ts(v),ctrl={k:ts(v) for k,v in ctrl.items()},lag=lag)
    if fit:
        y,mask=labels_for(p,days,names,ctrl,cut)
        data.y=ts(y);data.mask=ts(mask);data.exit=p.d[cut]
    return data
MODES=['full','static','local','instant','mean','trend','detail','interaction','noaux']
class Gate(nn.Module):
    def __init__(self,mode='full'):
        super().__init__()
        self.mode=mode
        self.register_buffer('center',torch.linspace(-1.,1.,BANDS))
        self.order=nn.Parameter(torch.tensor(-.15))
        self.global_logits=nn.Parameter(torch.zeros(2,BANDS))
        self.encoder=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,12))
        self.cross=nn.Linear(12,36,bias=False)
        self.read=nn.Sequential(nn.Linear(24,16),nn.SiLU(),nn.Linear(16,2,bias=False))
        self.aux=nn.Linear(12,1)
        # Preserve the order and hash of the original full checkpoints. Reserved, always zero.
        self.mix=nn.Parameter(torch.zeros(2),requires_grad=False)
        self.response=nn.Linear(4,2,bias=True)
        with torch.no_grad():
            self.response.weight.zero_()
            self.response.weight[:,0:2]=.015
            self.response.bias.zero_()
        if mode in ['static','mean']:
            for obj in [self.encoder,self.cross,self.read,self.aux]:
                obj.requires_grad_(False)
            self.order.requires_grad_(False)
        if mode=='mean':self.global_logits.requires_grad_(False)
        if mode=='local':self.cross.requires_grad_(False)
        if mode=='instant':self.order.requires_grad_(False)
        if mode=='noaux':self.aux.requires_grad_(False)
        self.matmul_memory=False
    def alpha(self):return .5+.5*self.order.sigmoid()
    def pooled(self,x):
        i=(MEM-1)
        if self.mode in ['static','mean']:
            a=self.global_logits.softmax(-1)
            p=a[None,None].expand(x.size(0),x.size(1)-i,-1,-1)
            return p,None
        # Exclude the dropped channel from every path, including attention, memory, and the auxiliary prediction.
        if self.mode=='trend':x=x*x.new_tensor([1.,0.,0.,0.,1.])
        elif self.mode=='detail':x=x*x.new_tensor([0.,1.,1.,0.,1.])
        scale=self.center.expand_as(x[...,0])
        z=self.encoder(torch.cat([x,scale[...,None]],-1))
        if self.mode not in ['local']:
            q,k,v=self.cross(z).chunk(3,-1)
            z=z+(q@k.transpose(-2,-1)/math.sqrt(12.)).softmax(-1)@v
        now=z[:,i:]
        if self.mode=='instant':
            mem=now
        else:
            age=weights(self.alpha(),MEM,x.device)
            # Project fractional memory across endpoint time, per channel per band.
            u=z.permute(0,2,3,1).contiguous()
            if self.matmul_memory:
                num=u.shape[-1]-i
                mat=F.pad(age.flip(0),(num-1,num-1)).unfold(0,u.shape[-1],1).flip(0)
                val=u.flatten(0,2)@mat.T
            else:
                val=F.conv1d(u.flatten(0,2).unsqueeze(1),age.flip(0)[None,None])
            mem=val.view(*u.shape[:3],-1).permute(0,3,1,2)
        logits=self.read(torch.cat((now,mem),-1)).transpose(-2,-1)+self.global_logits
        p=logits.softmax(-1)
        aux=None if self.mode=='noaux' else self.aux((p.mean(2).unsqueeze(-1)*now).sum(2)).squeeze(-1)
        return p,aux
    def forward(self,x,raw):
        p,aux=self.pooled(x)
        q=x[:,MEM-1:]
        a=(p[:,:,0]*q[...,0]).sum(-1)
        d=(p[:,:,1]*q[...,1]).sum(-1)
        z=raw[:,MEM-1:,2]/.02
        if self.mode=='interaction':
            a=a/(1.+.25*(p[:,:,0]*q[...,2]).sum(-1))
            d=d+.25*(p[:,:,1]*q[...,3]).sum(-1)
        if self.mode=='trend':d=torch.zeros_like(d)
        if self.mode=='detail':a=torch.zeros_like(a)
        return torch.stack([a*z,d],-1),p,aux
    def fit_loss(self,x,raw,y,mask):
        feat,p,aux=self(x,raw)
        if self.mode=='trend':feat=feat*feat.new_tensor([1.,0.])
        a,d=feat.unbind(-1)
        pred=self.response(torch.stack([a,d,a*d,torch.abs(a-d)],-1))
        m=mask
        fit=(pred-y[:,:,:2]).square().mean(-1)
        if aux is not None:fit=fit+.020*(aux-y[:,:,2]).square()
        if self.mode not in ['static','mean']:
            # Penalize excessive weights, never impose any named period.
            fit=fit+.002*(p*(p.clamp_min(1e-9)*BANDS).log()).sum(-1).mean(-1)
        return (fit*m).sum()/m.sum().clamp_min(1.)
def gate_hash(net):return statehash(net)
def gatefile(phase,src,mode,seed,ep,lag=5):
    return VIZ/'gates'/str(phase)/f'{src}_{mode}_{seed}_{ep}_lag{lag}.npz'
def get_gate(path,mode):
    net=Gate(mode).to(DEV)
    with np.load(path) as z:net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
def fit_gate(src,bank,mode,seed,epochs,batch=16,lr=.005):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Gate(mode).to(DEV)
    net.matmul_memory=mode not in ("full","static","instant","mean") or any(t.lag!=5 or t.exit<"2024-12-30" for t in bank.values())
    opt=torch.optim.AdamW([q for q in net.parameters() if q.requires_grad],lr=lr,weight_decay=.002)
    for epoch in range(epochs):
        tasks=[]
        for k in src:
            n=bank[k].valid.size(0)
            perm=rng.permutation(n)
            tasks.extend((k,j) for j in np.array_split(perm,math.ceil(n/batch)))
        rng.shuffle(tasks)
        losses=[]
        for key,inds in tasks:
            obj=bank[key]
            idx=ts(inds,torch.long)
            opt.zero_grad(set_to_none=True)
            loss=net.fit_loss(obj.x[idx],obj.raw[idx],obj.y[idx],obj.mask[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();losses.append(loss.detach())
        val=torch.stack(losses).mean().item()
        assert math.isfinite(val)
        yield net,epoch+1,val
def recombine(book,sc,sector,w=.5):
    return book.z(book.z(sc)*w+book.z(sector)*(1.-w))
def to_dense(pp,book,raw):
    shape=book.shape+raw.shape[2:]
    out=np.zeros(shape)
    out[:,pp.keys]=raw.swapaxes(0,1)
    return out
@torch.no_grad()
def output(net,pp,book,batch=24,weights_out=False):
    assert np.array_equal(pp.idx,book.days)
    v=pp.valid
    pred=[];attn=[]
    for j in range(0,len(v),batch):
        f,q,aux=net(pp.x[j:j+batch],pp.raw[j:j+batch])
        pred.append(f);attn.append(q)
    f=torch.cat(pred);a=torch.cat(attn)
    p0=torch_z(f,v)
    stock=torch_z(p0.sum(2),v,None)
    z=to_dense(pp,book,stock.cpu().numpy())
    gate=(a*v[:,:,None,None]).sum(0)/v.sum(0)[:,None,None]
    w=gate.cpu().numpy()@basis()
    if weights_out:return z,w,to_dense(pp,book,p0.cpu().numpy()),a
    return z,w
def train(args):
    bank={}
    for k in sorted(set(''.join(args.source))):
        bank[k]=get_panel(k,args.phase,True,lag=args.lag)
        b=bank[k]
        log(k,tuple(b.x.shape),b.mask.sum().item(),b.exit)
    summary=[]
    for seed in args.seeds:
        for mode in args.modes:
            for src in args.source:
                t0=time.perf_counter()
                dest=gatefile(args.phase,src,mode,seed,args.epochs,args.lag)
                receipt=dest.with_suffix('.json')
                if receipt.exists() and not args.redo:
                    summary.extend(json.loads(receipt.read_text()));continue
                stats0=[]
                for net,ep,ls in fit_gate(src,bank,mode,seed,args.epochs,args.batch,args.lr):
                    if ep in args.save or ep==args.epochs:
                        path=gatefile(args.phase,src,mode,seed,ep,args.lag)
                        export(net,path)
                        assert gate_hash(get_gate(path,mode))==gate_hash(net)
                        stats0.append(dict(source=src,phase=args.phase,seed=seed,mode=mode,epoch=ep,loss=ls,lag=args.lag,
                           alpha=net.alpha().item(),seconds=time.perf_counter()-t0,max_exit=max(bank[k].exit for k in src),hash=gate_hash(net)))
                summary.extend(stats0);dump(stats0,receipt)
                log(args.phase,src,seed,mode,round(ls,5),round(net.alpha().item(),3),round(time.perf_counter()-t0,1))
    write(summary,OUT/(args.label+'.csv'))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('phase',choices=['24a','24b','val','year'])
    a.add_argument('--source',nargs='+',default=SRCS)
    a.add_argument('--modes',nargs='+',default=['full'])
    a.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    a.add_argument('--epochs',type=int,default=4)
    a.add_argument('--save',nargs='+',type=int,default=[2])
    a.add_argument('--batch',type=int,default=20)
    a.add_argument('--lr',type=float,default=.005)
    a.add_argument('--lag',type=int,default=5)
    a.add_argument('--label',default='router')
    a.add_argument('--redo',action='store_true')
    train(a.parse_args())
