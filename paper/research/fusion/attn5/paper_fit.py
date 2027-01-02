"""Paper-inspired WaveDSTN control fitted on actual market panels, isolated by market.
Same signal dates, account and cut-off. Only the new paper control uses the next-session MSE label.
"""
import sys,json,time,gc,math
import numpy as np
from pathlib import Path
import torch
from alpha158 import R, D, P, NAMES, digest, prepare
from tinyopt import Adam
from wavedstn import WaveDSTN,graph_pool,haar
from torch.nn import functional as fn
import os
DEVICE=os.getenv('M0_DEVICE','cpu')
SEEDS=[17,29,43]
F=D/'fits'
PARAM=dict(d=16,heads=8,depth=5)
BATCH=8
MICRO=1
EPOCHS=4
LR=.0001
def show(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)
def graph_test():
    torch.manual_seed(11)
    q,k,v=[torch.randn(*shape,dtype=torch.float64,requires_grad=True) for shape in [(8,64),(8,64),(8,64,8)]]
    ok=torch.rand_like(q)>.1
    dense=fn.leaky_relu(q[:,:,None]+k[:,None,:],.2)
    valid=ok[:,None,:]&~torch.eye(64,dtype=bool)[None]
    a=dense.masked_fill(~valid,-torch.inf).softmax(-1)@v
    b=graph_pool(q,k,v,ok)
    dif=[(a-b).abs().max().item()]
    for x,y in zip(torch.autograd.grad(a.square().sum(),(q,k,v)),torch.autograd.grad(b.square().sum(),(q,k,v))):
        dif.append((x-y).abs().max().item())
    assert max(dif)<1.e-9
    r=torch.randn(6,20)
    torch.testing.assert_close(sum(haar(r)),r)
    show('dense GAT parity and gradients',dif)
class Data:
    def __init__(self,k):
        self.k=k
        meta=json.loads((R/f'{k}_alpha158.json').read_text('utf8'))
        self.off=meta['offset']
        # Stable date-major copy for fast reads of overlapping windows on this host.
        source=np.load(R/f'{k}_alpha158.npy',mmap_mode='r')
        target=R/f'{k}_byday.npy'
        if not target.exists():
            tmp=target.with_suffix('.inprogress.npy')
            data=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=source.shape[1:]+(158,))
            for j in range(0,len(data),16):
                data[j:j+16]=source[:,j:j+16].transpose(1,2,0)
            data.flush()
            del data
            tmp.replace(target)
        self.alpha=np.load(target,mmap_mode='r')
        for j in range(0,len(self.alpha),32):
            assert np.array_equal(self.alpha[j:j+32],source[:,j:j+32].transpose(1,2,0))
        del source
        with np.load(P/NAMES[k]/'tape.npz') as f:
            self.days=d=f['date']
            self.symbols=f['symbol']
            self.valid=f['valid']
            self.r=(f['ret']*100).astype('f4')
            self.fit=np.arange(d.searchsorted('2023-09-27'),d.searchsorted('2025-06-27')-20)
            self.test=np.where((d>='2025-07-01')&(d<='2026-12-16'))[0]-1
            assert d[self.fit[-1]+21]=='2025-06-27' and self.fit[0]-19==self.off
            assert d[self.test[0]]>'2025-06-27' and self.test[-1]==meta['stop']-1
            # Train-only label at the next open to following open including dividend cash.
            il=f['live']
            start=self.fit+1
            end=start+1
            y=(f['intraday'][start]*(f['overnight'][end]+f['cashadj'][end])-1)*100
            use=self.valid[self.fit]&il[start]&il[end]&np.isfinite(y)
            self.y=np.where(use,y,np.nan).astype('f4')
            assert d[end[-1]]<'2025-06-27'
        show(k,'train / test',len(self.fit),len(self.test),d[self.fit[0]],d[self.fit[-1]],d[self.test[0]],d[self.test[-1]])
    def batch(self,days):
        # Union only across the 20 dates of the individual historical window.
        # Zero padding for unequal union sizes never participates as a neighbor.
        hist=days[:,None]+np.arange(-19,1)
        members=[np.flatnonzero(self.valid[q].any(0)) for q in hist]
        n=max(map(len,members))
        ids=np.zeros((len(hist),n),dtype='int64')
        for j,part in enumerate(members):ids[j,:len(part)]=part
        padding=np.arange(n)[None,:]<np.asarray(list(map(len,members)))[:,None]
        t=hist[:,None,:]
        s=ids[:,:,None]
        valid=self.valid[t,s]&padding[...,None]
        assert (valid.sum(1)>100).all()
        x=np.asarray(self.alpha[t-self.off,s])
        r=self.r[t,s]
        return ids,torch.from_numpy(x),torch.from_numpy(r),torch.from_numpy(valid)
def fit(ds,sd,bench=False):
    torch.manual_seed(sd)
    rng=np.random.default_rng(sd)
    net=WaveDSTN(**PARAM).to(DEVICE)
    opt=Adam(net,LR)
    t=time.perf_counter()
    losses=[]
    monitor={name:p for name,p in net.named_parameters() if name in ['blocks.0.w','graph.qk.weight','lh.q.weight','hl.q.weight','final.weight','detail.weight','trend.weight']}
    original={n:p.detach().clone() for n,p in monitor.items()}
    grads={n:0. for n in monitor}
    for ep in range(EPOCHS):
        order=rng.permutation(len(ds.fit))
        sq=0.
        total=0
        for j in range(0,len(order),BATCH):
            ix=order[j:j+BATCH]
            num=np.isfinite(ds.y[ix]).sum()
            opt.zero_grad()
            count=0
            for a in range(0,len(ix),MICRO):
                ii=ix[a:a+MICRO]
                ids,x,r,valid=ds.batch(ds.fit[ii])
                y=torch.from_numpy(ds.y[ii[:,None],ids])
                ok=valid[:,:,-1]&torch.isfinite(y)
                values=net(x.to(DEVICE),r.to(DEVICE),valid.to(DEVICE)).cpu()
                err=values[ok]-y[ok]
                loss=err.square().sum()/float(num)
                loss.backward()
                sq+=float(loss.detach())*num
                count+=len(err)
                del values,err,x,loss
            assert count==num
            for name,p in monitor.items():grads[name]=max(grads[name],p.grad.norm().item())
            total+=count
            opt.step()
            if j==0 or j%128==0 or bench:show(ds.k,sd,DEVICE,'epoch',ep+1,'day',j+len(ix),'mse',round(sq/total,5),'s',round(time.perf_counter()-t,2),'MB',torch.cuda.max_memory_reserved()//1048576)
            if bench and j>=24:return
        losses.append(sq/total)
    delta={n:float((p.detach()-original[n]).norm()) for n,p in monitor.items()}
    assert min(grads.values())>0 and min(delta.values())>0 and np.isfinite(losses).all()
    dest=F/f'{ds.k}_M0_{sd}.npz'
    np.savez_compressed(dest,**{n:t.detach().cpu().numpy() for n,t in net.state_dict().items()})
    obj=dict(model='M0',pool=ds.k,seed=sd,train_days=len(ds.fit),start=ds.days[ds.fit[0]],last=ds.days[ds.fit[-1]],exit=ds.days[ds.fit[-1]+2],hash=digest(dest),epochs=EPOCHS,batch=BATCH,micro=MICRO,lr=LR,
        nparam=sum(p.numel() for p in net.parameters()),max_grad=grads,weight_delta=delta,epoch_loss=losses,config=PARAM,
        code=digest(Path(__file__)),network=digest(D/'wavedstn.py'),device=DEVICE)
    dest.with_suffix('.json').write_text(json.dumps(obj,indent=2),'utf8')
    show('trained',ds.k,sd,losses,round(time.perf_counter()-t,1))
    return net
@torch.no_grad()
def score(ds,net):
    net.to(DEVICE).eval()
    out=np.zeros_like(ds.valid[ds.test],dtype=float)
    for j in range(0,len(out),MICRO):
        days=ds.test[j:j+MICRO]
        ids,x,r,valid=ds.batch(days)
        pred=net(x.to(DEVICE),r.to(DEVICE),valid.to(DEVICE)).double().cpu().numpy()
        assert np.isfinite(pred).all()
        for i,d in enumerate(days):
            good=valid[i,:,-1].numpy()
            use=ids[i,good]
            assert np.array_equal(use,np.flatnonzero(ds.valid[d]))
            y=pred[i,good]
            assert y.std()>1.e-9
            out[i+j,use]=(y-y.mean())/y.std()
    return out
def run(k,bench):
    prepare(k)
    ds=Data(k)
    out={}
    for sd in SEEDS:
        path=F/f'{k}_M0_{sd}.npz'
        meta=path.with_suffix('.json')
        if bench:return fit(ds,sd,True)
        if meta.exists():
            obj=json.loads(meta.read_text('utf8'))
            assert obj['hash']==digest(path) and obj['config']==PARAM and obj['code']==digest(Path(__file__)) and obj['network']==digest(D/'wavedstn.py')
            net=WaveDSTN(**PARAM)
            with np.load(path) as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
        else:
            net=fit(ds,sd)
        out[str(sd)]=score(ds,net)
        show('scored',k,sd)
        del net
        gc.collect()
    path=R/f'{k}_M0.npz'
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,signal=ds.days[ds.test],trade=ds.days[ds.test+1],symbols=ds.symbols,**out)
    tmp.replace(path)
    show('saved',k,path.name,digest(path))
if __name__=='__main__':
    torch.set_num_threads(5)
    torch.use_deterministic_algorithms(True)
    graph_test()
    run(sys.argv[1],'--bench' in sys.argv)
