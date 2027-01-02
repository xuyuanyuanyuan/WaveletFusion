"""Adaptive causal wavelets and fractional volatility dynamics for open-to-open returns."""
from bridge import *
import torch, math, argparse
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
K=96
D=16
H=5
CONTEXT=2*D+K
ARMS=['N','A','B','C','D','E']
def ts(a,typ=torch.float32,device=DEV):
    return torch.as_tensor(np.ascontiguousarray(a),dtype=typ,device=device)
def trailing(x,k):
    c=np.concatenate([np.zeros_like(x[:1]),np.cumsum(x,axis=0,dtype='f8')])
    return c[1:]-c[np.maximum(np.arange(1,len(c))-k,0)]
def relative(x,valid,sd=1.e-6):
    m=valid.sum(1,keepdims=True).clip(1)
    y=x-np.where(valid,x,0.).sum(1,keepdims=True)/m
    s=np.sqrt(np.where(valid,y*y,0.).sum(1,keepdims=True)/m).clip(sd)
    return np.where(valid,(y/s).clip(-5.,5.),0.)
def signals(t):
    v=t['valid']
    r=t['ret'].clip(-.3,.3)
    u=np.log1p(r)
    o=np.log(t['overnight'].clip(.70,1.3))
    day=np.log(t['intraday'].clip(.70,1.3))
    b=t['benchmark_tr']
    br=np.r_[0.,b[1:]/b[:-1]-1.]
    s=np.sqrt(trailing(r*r,64)/64).clip(.005,.10)
    ctrl=[]
    for h in (1,5,22,60,120,240):
        scale=s*np.sqrt(h)
        t1=trailing(u,h)/scale
        ctrl.append(t1.clip(-6,6))
        ctrl.append(relative(t1,v))
        if h<=60:
            ctrl.append(np.log((trailing(r*r,h)/h+1.e-7)/s**2).clip(-6,4))
            ctrl.append(relative(trailing(o,h)/scale,v))
            ctrl.append(relative(trailing(day,h)/scale,v))
    b60=(trailing(r*br[:,None],60)-trailing(r,60)*trailing(br,60)[:,None]/60)
    beta=b60/np.maximum(1.e-6,trailing(br*br,60)-trailing(br,60)**2/60)[:,None]
    ctrl.extend([np.log(s/.015),relative(np.log(s),v),beta.clip(-1.,3.)-1.])
    return r,np.stack(ctrl,-1).astype('f4'),s
NC=27
def labels(p,s):
    # At origin i, path m=0..4 starts at open i+1+m, ends at open i+2+m.
    y=p.y.astype('f8')
    ok=np.isfinite(y)
    obs=p.t
    following=obs['intraday'][1:-1]*(obs['overnight'][2:]+obs['cashadj'][2:])-1.
    y1=np.zeros_like(y);y1[:-2]=following
    assert np.max(abs(y1[ok]-y[ok]))<1e-5
    active=np.zeros_like(ok);active[:-2]=obs['live'][1:-1]&obs['live'][2:]
    n=p.n
    j=np.arange(n-H-1)
    path=y1[j[:,None]+np.arange(H)].transpose(0,2,1)
    flags=active[j[:,None]+np.arange(H)].all(1)
    out=np.zeros(y.shape+(H+3,),dtype='f4')
    out[j,:,3:]=(path/s[j,:,None]).clip(-7,7)
    val=obs['valid'].copy()
    val[j]&=flags
    val[len(j):]=False
    for col,h in enumerate([5,20]):
        yy=p.labels(h).astype('f8')
        mask=np.isfinite(yy)
        ranks=rankdata(yy,axis=1,nan_policy='omit')
        out[...,col]=relative(ranks,mask)
        val&=mask
        if h==H:out[...,2]=relative(np.clip(yy/s,-10,10),mask)
    return out,val
def panel(key,phase,fit=True):
    p=Pool(key)
    r,x,s=signals(p.t)
    assert x.shape[2]==NC and np.isfinite(x).all()
    if fit:
        y,mask=labels(p,s)
        idx=p.train(phase,20)
        a=idx[0];b=idx[-1]+1
        assert p.d[b-1+21]<=CUT[phase]
        names=np.flatnonzero(mask[a:b].any(0))
        return NS(key=key,days=p.d[a:b],exit=p.d[b-1+21],stocks=len(names),
            r=ts(r[a-CONTEXT+1:b,names].T),x=ts(x[a:b,names].transpose(1,0,2)),
            y=ts(y[a:b,names].transpose(1,0,2)),valid=ts(mask[a:b,names].T))
    days=dates(p,phase)
    a,b=days[0],days[-1]+1
    keys=np.flatnonzero(p.t['valid'][a:b].any(0))
    return NS(key=key,days=p.d[days],indices=days,stocks=len(keys),keys=keys,
        r=ts(r[a-CONTEXT+1:b,keys].T),x=ts(x[a:b,keys].transpose(1,0,2)),
        v=p.t['valid'][a:b,keys].T,s=s[a:b,keys].T)
def haar(r):
    # One extra endpoint lets the first included endpoint see its own causal difference.
    cs=F.pad(r.double().cumsum(1),(1,0))
    t=torch.arange(2*D,r.size(1)+1,device=r.device)[:,None]
    d=torch.arange(1,D+1,device=r.device)[None]
    raw=((cs[:,t]-2.*cs[:,t-d]+cs[:,t-2*d])/(2*d)).float()
    q=raw*(2*d.float()).sqrt()/.01
    e=torch.log1p(q.square())
    z=torch.asinh(q)
    return e[:,1:],z[:,1:],z[:,1:]-z[:,:-1],e[:,1:]-e[:,:-1]
def pow0(x,a):
    return torch.where(x==0,0.,torch.exp(x.clamp_min(1).log()*a))
def weights(a,k,device):
    x=torch.arange(k+1,device=device,dtype=torch.float32)
    z=pow0(x,a)
    return (z[1:]-z[:-1])/z[-1]
class Fusion(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.scalar=arm in ('A','B')
        self.depth=1 if arm=='A' else 2 if arm=='B' else 16
        self.order=nn.Parameter(torch.zeros(()))
        if self.scalar:
            self.gate=nn.Linear(17,D)
            nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
        elif arm=='R':
            self.raw=nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,16))
        else:
            self.enc=nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,16))
            self.read=nn.Linear(16,1)
            if arm in ('D','E','F'):
                self.qkv=nn.Linear(16,48,bias=False)
                self.out=nn.Linear(16,16)
            if arm=='F':self.order.requires_grad_(False)
    def alpha(self):return .5+.5*self.order.sigmoid()
    def forward(self,r,debug=False):
        if self.arm=='R':
            u=r[:,32:]/.01
            v=r[:,31:-1]/.01
            a=torch.asinh(u);e=torch.log1p(u*u)
            z=self.raw(torch.stack((a,e,a-torch.asinh(v),e-torch.log1p(v*v),u.sign()),-1))
            p=None
        else:
            e,detail,dd,de=haar(r)
            if self.scalar:
                p=self.gate(torch.cat((r[:,32:,None].sign(),e),-1)).softmax(-1)
                z=(p*e).sum(-1,keepdim=True)
                if self.arm=='B':z=torch.cat((z,(p*detail).sum(-1,keepdim=True)),-1)
            else:
                scale=torch.arange(1,D+1,device=r.device,dtype=e.dtype)/D
                x=self.enc(torch.stack((detail,e,dd,de,scale.expand_as(e)),-1))
                if hasattr(self,'qkv'):
                    q,k,v=self.qkv(x).chunk(3,-1)
                    attn=(q@k.transpose(-2,-1)/4.).softmax(-1)
                    x=x+self.out(attn@v)
                p=self.read(x).squeeze(-1).softmax(-1)
                z=(x*p.unsqueeze(-1)).sum(-2)
        # Flatten n_stock * n_channel into the batch to evaluate one causal kernel at once.
        w=weights(self.alpha(),K,r.device) if self.arm!='F' else r.new_full((K,),1./K)
        zt=z.transpose(1,2).contiguous()
        m=F.conv1d(zt.flatten(0,1).unsqueeze(1),w.flip(0)[None,None])
        m=m.view(*zt.shape[:2],-1).transpose(1,2)
        if debug:return m,p,z,w
        return m
class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.fx=Fusion(arm) if arm!='N' else None
        nm=self.fx.depth if self.fx else 0
        self.future=nn.Parameter(torch.tensor(-.3))
        self.trunk=nn.Sequential(nn.Linear(NC+nm,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.score=nn.Linear(24,4)
        # A-D allow fused information in the return and variance levels.
        # E additionally conditions both SDE coefficients on the complete memory vector.
        self.condition=arm in ('E','F','R')
        dim=1+(nm if self.condition else 0)
        self.mu=nn.Sequential(nn.Linear(dim,12),nn.Tanh(),nn.Linear(12,1))
        self.sg=nn.Sequential(nn.Linear(dim,12),nn.Tanh(),nn.Linear(12,1))
        if nm:self.load=nn.Linear(nm,1,bias=False)
        g=torch.Generator().manual_seed(927)
        z=torch.randn(4,H,generator=g)
        self.register_buffer('noise',torch.cat((z,-z)))
    def future_alpha(self):return .5+.5*self.future.sigmoid()
    def forward(self,r,x,sim=True,debug=False):
        b,n=x.shape[:2]
        if self.fx:
            if debug:m,pg,z,w=self.fx(r,True)
            else:m=self.fx(r)
            q=self.trunk(torch.cat((x,m),-1))
            past=.15*torch.tanh(self.load(m)).flatten()
        else:
            m=None
            q=self.trunk(x)
            past=x.new_zeros(b*n)
        raw=self.score(q).flatten(0,1)
        out=raw[:,:2]
        c=raw[:,2].clamp(-4.,3.)
        dr=.05*torch.tanh(raw[:,3])
        if not sim:return out.view(b,n,2)
        a=self.future_alpha()
        u=torch.arange(H,device=r.device,dtype=r.dtype)
        A=(pow0(u+1,a)-pow0(u,a))/torch.lgamma(a+1).exp()
        B=pow0(u+1,a-1)/torch.lgamma(a).exp()
        prev=past[:,None].expand(-1,len(self.noise))
        if self.condition:
            m0=m.flatten(0,1).unsqueeze(1).expand(-1,len(self.noise),-1)
        trajectory=[];mv=[];sg=[]
        for t in range(H):
            inp=prev[:,:,None]
            if self.condition:inp=torch.cat((inp,m0),-1)
            mv.append(.10*self.mu(inp).squeeze(-1)-.15*prev)
            sg.append(.30*torch.tanh(self.sg(inp).squeeze(-1))*self.noise[:,t])
            prev=past[:,None]+sum(A[t-j]*mv[j]+B[t-j]*sg[j] for j in range(t+1))
            trajectory.append((c[:,None]+prev).clamp(-5.,4.))
        L=torch.stack(trajectory,-1)
        v=L.exp().mean((1,2))
        result=(out,dr,L,v)
        if debug and self.fx:return result,(m,pg,z,w)
        return result
def loss_fn(pred,y,mask):
    out,dr,L,v=pred
    m=mask.flatten()
    y=y.flatten(0,1)
    ret=y[:,3:]
    lv=ret.square().mean(1)
    downside=ret.clamp_max(0).square().mean(1)
    # Closed-form lower partial second moment of N(dr, exp(L)).
    sd=(L*.5).exp();u=dr[:,None,None]/sd
    ds=((sd.square()+dr[:,None,None].square())*.5*torch.erfc(u/math.sqrt(2.))
        -dr[:,None,None]*sd*torch.exp(-.5*u.square())/math.sqrt(2*math.pi)).mean((1,2)).clamp_min(1e-5)
    ll=-.5*(L+(ret[:,None]-dr[:,None,None]).square()*(-L).exp()).sum(-1)
    nll=-(ll.logsumexp(1)-math.log(ll.shape[1]))/H
    risk=v.log()+lv/v+.20*(ds.log()+downside/ds)+.25*nll
    # Predict normalized 5/20d cross-sectional ranks, signed 5d return and 5d risk.
    pr=(out-y[:,:2]).square().mean(-1)
    sign=(dr*4.-.15*y[:,2]).square()
    total=pr+.30*sign+.15*risk
    return (total*m).sum()/m.sum().clip(min=1)
def statehash(net):
    h=hashlib.sha256()
    for a,b in net.state_dict().items():h.update(a.encode());h.update(b.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def fit(src,data,arm,seed,epochs=6,bs=24,lr=.003,checkpoints=()):
    torch.manual_seed(seed)
    net=Model(arm).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    rng=np.random.default_rng(seed)
    seq=[]
    for e in range(1,epochs+1):
        batches=[]
        for k in src:
            pool=data[k]
            order=rng.permutation(pool.stocks)
            batches.extend((k,a) for a in np.array_split(order,math.ceil(len(order)/bs)))
        rng.shuffle(batches)
        ls=[]
        for k,a in batches:
            pp=data[k]
            idx=ts(a,torch.long)
            opt.zero_grad(set_to_none=True)
            pred=net(pp.r[idx],pp.x[idx])
            loss=loss_fn(pred,pp.y[idx],pp.valid[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            ls.append(loss.detach())
        loss=torch.stack(ls).mean().item()
        assert np.isfinite(loss)
        seq.append(loss)
        if e in checkpoints or e==epochs:
            yield net,e,seq.copy()
@torch.no_grad()
def infer(net,pp,bs=24,detail=False):
    ret=[];gates=[]
    for a in range(0,pp.stocks,bs):
        r=pp.r[a:a+bs];x=pp.x[a:a+bs]
        if detail and net.fx:
            (out,dr,L,v),(m,p,z,w)=net(r,x,debug=True)
            if p is not None:gates.append(p[:,-len(pp.days):].cpu().numpy())
        else:out,dr,L,v=net(r,x)
        # Variances and daily signed return are in units of lagged local volatility.
        v2=L.exp()
        sd=v2.sqrt();u=dr[:,None,None]/sd
        ds=((v2+dr[:,None,None].square())*.5*torch.erfc(u/math.sqrt(2.))
           -dr[:,None,None]*sd*torch.exp(-.5*u.square())/math.sqrt(2*math.pi)).mean((1,2))
        pred=torch.cat((out,dr[:,None],v[:,None],ds[:,None]),1).reshape(*x.shape[:2],5)
        ret.append(pred.cpu().numpy())
    y=np.concatenate(ret).astype(float)
    y[:,:,2]*=pp.s
    y[:,:,3:]*=pp.s[:,:,None]**2
    assert np.isfinite(y).all()
    return y,np.concatenate(gates) if gates else None
def export(net,dest):
    save(dest,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
def restore(path,arm):
    net=Model(arm)
    with np.load(path,allow_pickle=False) as z:net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.to(DEV).eval()
def pathof(phase,src,arm,seed,e):
    return VIZ/'net'/phase/f'{src}_{arm}_{seed}_{e}.npz'
def train(args):
    log(DEV,args)
    banks={k:panel(k,args.phase) for k in sorted(set(''.join(args.source)))}
    for k,b in banks.items():log(k,b.r.shape,b.x.shape,b.valid.sum().item(),b.exit)
    out=[]
    for seed in args.seeds:
        for src in args.source:
            for arm in args.arms:
                name=f'{args.phase}_{src}_{arm}_{seed}'
                final=pathof(args.phase,src,arm,seed,args.epochs)
                stat=final.with_suffix('.json')
                if stat.exists() and not args.redo:
                    out.extend(json.loads(stat.read_text()));continue
                t=time.perf_counter()
                rows=[]
                for net,e,ls in fit(src,banks,arm,seed,args.epochs,args.batch,args.lr,args.save):
                    dest=pathof(args.phase,src,arm,seed,e)
                    export(net,dest)
                    row=dict(phase=args.phase,source=src,arm=arm,seed=seed,epoch=e,loss=ls[-1],loss1=ls[0],
                        alpha=net.fx.alpha().item() if net.fx else None,future=net.future_alpha().item(),
                        parms=sum(v.numel() for v in net.parameters()),max_exit=max(banks[k].exit for k in src),
                        hash=statehash(net),seconds=time.perf_counter()-t)
                    assert row['hash']==statehash(restore(dest,arm))
                    rows.append(row)
                dump(rows,stat)
                out+=rows
                log(name,'loss',round(row['loss'],5),'a',round(row['alpha'] or 0,4),'seconds',round(row['seconds'],2))
                del net
    write(out,OUT/(args.label+'.csv'))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('phase',choices=['val','year'])
    a.add_argument('--source',nargs='+',default=SRCS)
    a.add_argument('--arms',nargs='+',default=ARMS+['R'])
    a.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    a.add_argument('--epochs',type=int,default=6)
    a.add_argument('--save',type=int,nargs='+',default=[2,4])
    a.add_argument('--batch',type=int,default=24)
    a.add_argument('--lr',type=float,default=.003)
    a.add_argument('--label',default='fit')
    a.add_argument('--redo',action='store_true')
    train(a.parse_args())
