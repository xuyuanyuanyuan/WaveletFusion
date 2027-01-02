from pathlib import Path
import sys,os,json,time,hashlib
from alpha158 import NAMES,P,R,D,digest
import torch,numpy as np
from tinyopt import Adam
from wavedstn import WaveDSTN
from multiscale import MultiWave,TimeMixer
models={'WaveDSTN':lambda:WaveDSTN(d=16,heads=8,depth=5),'MultiWave':MultiWave,'TimeMixer':TimeMixer,'RawGRU':lambda:MultiWave(raw=True)}
seeds=[17,29,43]
torch.set_num_threads(2)
device='cuda'
k=sys.argv[1]
assert k in NAMES and torch.cuda.is_available()
print(torch.__version__,torch.cuda.get_device_name(),k,flush=True)
def T(a):return torch.as_tensor(a,device=device)
meta=json.loads((R/f'{k}_alpha158.json').read_text())
offset=meta['offset']
tape=P/NAMES[k]/'tape.npz'
features=R/f'{k}_alpha158.npy'
assert meta['tape']==digest(tape) and meta['features']==digest(features)
alpha=T(np.load(features).transpose(1,2,0).copy())
with np.load(tape) as f:
    d=f['date']; symbols=f['symbol']; valid=f['valid']; live=f['live']
    fit=np.arange(d.searchsorted('2023-09-27'),d.searchsorted('2025-06-27')-20)
    test=np.flatnonzero((d>='2025-07-01')&(d<='2026-12-16'))-1
    assert fit[0]-24==offset and d[fit[-1]+21]=='2025-06-27'
    assert len(test)==(369 if k=='C' else 357) and len(fit)==(418 if k=='C' else 399)
    assert all(d[test-5]<d[test]) and test[-1]<offset+len(alpha)
    ret=T((f['ret']*100).astype('f4'))
    assert ret.isfinite().all() and alpha.isfinite().all()
    enter=fit+1;leave=fit+2
    y=(f['intraday'][enter]*(f['overnight'][leave]+f['cashadj'][leave])-1)*100
    y=T(np.where(valid[fit]&live[enter]&live[leave]&np.isfinite(y),y,np.nan).astype('f4'))
    mask=T(valid)
# Only observed history up to t-5 can enter the graph. Stock membership at t only masks targets and orders.
unions={}
for i in np.r_[fit,test]:
    unions[i]=np.flatnonzero(valid[i-24:i-4].any(0)|valid[i])
width=max(map(len,unions.values()))
print('dates',len(fit),d[fit[0]],d[fit[-1]],d[leave[-1]],'eval',d[test[0]+1],d[test[-1]+1],len(test),'stocks',width)
indices=np.zeros((len(d),width),dtype='int64')
pick=np.zeros(indices.shape,dtype=bool)
for i,a in unions.items():
    indices[i,:len(a)]=a;pick[i,:len(a)]=True
ix=T(indices);keep=T(pick);lag=torch.arange(-24,-4,device=device)
def batch(days):
    ids=ix[days]
    dates=days[:,None,None]+lag
    use=keep[days]
    stocks=ids[:,:,None]
    validhist=mask[dates,stocks]&use[:,:,None]
    return ids,alpha[dates-offset,stocks],ret[dates,stocks],validhist,use&mask[days[:,None],ids]
@torch.no_grad()
def score(net):
    net.eval()
    z=torch.zeros((len(test),valid.shape[1]),dtype=torch.float64,device=device)
    for b in range(0,len(test),8):
        ids,x,r,m,v=batch(T(test[b:b+8]))
        p=net(x,r,m).double()
        n=v.sum(-1,keepdim=True)
        centered=(p-(p*v).sum(-1,keepdim=True)/n)*v
        std=((centered.square().sum(-1,keepdim=True))/n).sqrt()
        assert std.min()>1e-10
        z[b:b+len(p)].scatter_add_(1,ids,centered/std)
    out=z.cpu().numpy()
    assert np.isfinite(out).all() and not out[~valid[test]].any()
    assert np.max(np.abs(out.sum(1)))<1e-6
    np.testing.assert_allclose(np.square(out).sum(1),valid[test].sum(1),rtol=1e-6)
    return out
def fit_one(method,seed):
    stamp=time.monotonic()
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=models[method]().to(device)
    lr=1e-4 if method=='WaveDSTN' else 1e-3
    opt=Adam(net,lr)
    start={n:p.detach().clone() for n,p in net.named_parameters()}
    losses=[]; fit_days=T(fit)
    for e in range(4):
        se=0;num=0
        net.train()
        for j,idx in enumerate(torch.split(T(rng.permutation(len(fit))),8)):
            ids,x,r,m,v=batch(fit_days[idx])
            target=y[idx[:,None],ids]
            ok=v&target.isfinite()
            opt.zero_grad()
            pred=net(x,r,m)
            diff=(pred-target.nan_to_num())*ok
            err=diff.square().sum()
            loss=err/ok.sum()
            if hasattr(net,'reg'):loss=loss+net.reg()
            loss.backward()
            opt.step()
            se=se+err.detach();num=num+ok.sum()
            if e==0 and j==0:print(method,seed,'first',loss.item(),round(time.monotonic()-stamp,2))
        assert num==y.isfinite().sum()
        losses.append((se/num).item())
        print(method,seed,'epoch',e+1,'mse',round(losses[-1],6),'sec',round(time.monotonic()-stamp,1))
    updates={n:float((p.detach()-start[n]).norm().item()) for n,p in net.named_parameters()}
    assert all(np.isfinite(losses)) and max(updates.values())>0
    pred=score(net)
    prefix=R/f'{k}_{method}_{seed}'
    torch.save(net.state_dict(),prefix.with_suffix('.pt'))
    np.save(prefix.with_suffix('.npy'),pred)
    info=dict(pool=k,model=method,seed=seed,nparam=sum(p.numel() for p in net.parameters()),lr=lr,train=len(fit),obs=int(num),loss=losses,updates=updates,elapsed=time.monotonic()-stamp,code={f:digest(D/f)for f in ['fit.py','multiscale.py','wavedstn.py','alpha158.py','tinyopt.py']},weights=digest(prefix.with_suffix('.pt')),signal=digest(prefix.with_suffix('.npy')))
    prefix.with_suffix('.json').write_text(json.dumps(info))
    return pred,info
for method in sys.argv[2:] or models:
    seq={};stats=[]
    for seed in seeds:
        file=R/f'{k}_{method}_{seed}.json'
        if file.exists():
            st=json.loads(file.read_text())
            assert all(digest(D/f)==h for f,h in st['code'].items())
            assert digest(file.with_suffix('.npy'))==st['signal']
            a=np.load(file.with_suffix('.npy'))
        else:a,st=fit_one(method,seed)
        seq[str(seed)]=a;stats.append(st)
    out=R/f'{k}_{method}.npz'
    np.savez_compressed(out,signal=d[test],trade=d[test+1],cutoff=d[test-5],symbols=symbols,**seq)
    out.with_suffix('.json').write_text(json.dumps(dict(info=stats,sha=digest(out),inputs=meta),indent=2))
    print('DONE',method,k,flush=True)
