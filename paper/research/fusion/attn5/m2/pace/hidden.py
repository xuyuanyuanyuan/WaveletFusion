"""After the planned tests. Compare ability to read past slope changes from stored representations."""
from test_paths import H,M,W,P,MK,LENS,sha,write,setup,match,band_data,pref,ridge,pair_accuracy
import sys,time,os,json,math
import numpy as np
sys.path.insert(0,str(W))
from local_fit import F,R,SEEDS,torch,env,DEV,flush
from extensions import Extended, smooth96,price
from wavedstn import WaveDSTN
from paper_fit import Data,PARAM

WIDTHS=[1,2,3,4,5,7,10,13,16,21,25,30,45,60,90,120]
def restore(net,path):
    with np.load(path) as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()

@torch.no_grad()
def m0(k,t,days):
    meta=json.loads((R/f'{k}_alpha158.json').read_text('utf8'))
    src=R/f'{k}_alpha158.npy'
    assert sha(src)==meta['features'] and sha(W/'alpha158.py')==meta['code']
    assert sha(P/MK[k]/'tape.npz')==meta['tape']
    ds=Data.__new__(Data)
    ds.alpha=np.load(src,mmap_mode='r').transpose(1,2,0)
    ds.valid=t['valid'];ds.r=(t['ret']*100).astype('f4')
    ds.off=meta['offset']
    assert days[0]-19>=ds.off and days[-1]<meta['stop']
    nets=[]
    out=np.zeros((len(days),len(t['symbol']),len(SEEDS),16),'f4')
    hidden={}
    for s in SEEDS:
        path=F/f'{k}_M0_{s}.npz'
        info=json.loads(path.with_suffix('.json').read_text('utf8'))
        assert info['hash']==sha(path) and info['config']==PARAM and info['network']==sha(W/'wavedstn.py')
        net=restore(WaveDSTN(**PARAM),path)
        net.out.register_forward_pre_hook(lambda m,q,s=s:hidden.update({s:q[0].numpy()}))
        nets.append(net)
    with np.load(R/f'{k}_M0.npz') as z:
        p=len(z['signal'])//2
        ix=int(np.where(t['date']==z['signal'][p])[0][0])
        ids,x,r,v=ds.batch(np.array([ix]))
        for s,net in zip(SEEDS,nets):
            y=net(x,r,v).numpy()[0,v[0,:,-1]].astype(float)
            y=(y-y.mean())/y.std()
            assert abs(y-z[str(s)][p,ids[0,v[0,:,-1]]]).max()<.005
    start=time.perf_counter()
    for i in range(0,len(days),2):
        block=days[i:i+2]
        ids,x,r,v=ds.batch(block)
        for a,(s,net) in enumerate(zip(SEEDS,nets)):
            pred=net(x,r,v).numpy()
            y=hidden[s].reshape(len(block),ids.shape[1],-1)
            assert y.shape[-1]==16 and np.isfinite(y).all()
            np.testing.assert_allclose((y@net.out.weight.numpy().T).squeeze(-1)+net.out.bias.numpy(),pred,atol=1e-5)
            for j,d in enumerate(block):
                use=v[j,:,-1].numpy()
                np.testing.assert_array_equal(np.flatnonzero(ds.valid[d]),ids[j,use])
                out[i+j,ids[j,use],a]=y[j,use]
        if i%260==0:print('M0',k,i,len(days),round(time.perf_counter()-start,2),flush=True)
    return out
@torch.no_grad()
def m2(k,t,days,src):
    # Local panel_long uses [days[0], days[-1]] with contiguous days only.
    assert np.all(np.diff(days)==1)
    b,_,_,_=env.market(k,'strict')
    pp=env.panel_long(b.p,days)
    y=np.zeros((len(days),len(t['symbol']),len(SEEDS),16),'f4')
    for a,s in enumerate(SEEDS):
        path=F/f'{k}_M2_{s}.npz'
        assert sha(path)==src['fits'][a]['weight']
        net=restore(Extended('M2').to(DEV),path)
        probs=torch.cat([net.pooled(x)[0] for x in pp.x.split(10)]).clamp_min(1e-12).log()
        center=lambda x:x-x.mean(-1,keepdim=True)
        delta=center(probs)-center(net.global_logits)
        hist=smooth96(pp.x[...,2],net.alpha())
        wd=(2*hist+.5*delta[:,:,1]).softmax(-1)
        y[:,pp.keys,a]=(wd*pp.x[:,95:,:,1]).cpu().numpy().transpose(1,0,2)
    return y
def direct(t,days):
    r=t['ret'].clip(-.3,.3)
    c=pref(np.log1p(r))
    z=pref(r*r)
    e=days-4
    s=np.sqrt(np.maximum((z[e]-z[e-120])/120,0)).clip(.005,.10).astype('f4')
    d=np.array(WIDTHS)
    q=c[e,None]-2*c[e[:,None]-d]+c[e[:,None]-2*d]
    return np.arcsinh(q.transpose(0,2,1).astype('f4')/np.sqrt(2*d).astype('f4')/s[:,:,None])
def run(k):
    P0=P/MK[k]/'tape.npz'
    src=json.loads((H/f'{k}_source.json').read_text('utf8'))
    assert sha(P0)==src['tape']
    with np.load(P0) as f:t={s:f[s] for s in ['ret','live','valid','date','symbol']}
    with np.load(H/f'{k}_frozen.npz') as z:
        tr=z['train'][5:];te=z['test']
        base=z['basis'];unscaled=z['unscaledD']
    markers={}
    for name,fn in [('M0',lambda:m0(k,t,np.r_[tr,te]-5)),('M2',lambda:np.concatenate([m2(k,t,tr,src),m2(k,t,te,src)],axis=0))]:
        out=H/f'{k}_{name}hidden.npz'
        if not out.exists():
            arr=fn()
            np.savez_compressed(out,hidden=arr,days=np.r_[tr,te])
            del arr
            flush()
        with np.load(out) as f:
            np.testing.assert_array_equal(f['days'],np.r_[tr,te])
            markers[name]=f['hidden']
    ok=t['valid'][te]
    np.testing.assert_allclose(markers['M2'][len(tr):].sum(-1).mean(-1)[ok],unscaled[ok],atol=5e-6)
    alpha=markers['M2'].sum(-1,keepdims=True)
    features=dict(M0=markers['M0'],wD=markers['M2'],pooled=alpha,plain=direct(t,np.r_[tr,te]))
    features.update(band_data(t,np.r_[tr,te],base))
    ref,_=setup(t,tr);test,_=setup(t,te)
    ok=t['valid'][te-5]
    keep=t['valid'][tr-5]
    valid=test[10]['ok'] & test[60]['ok'] & (test[10]['sign']==test[60]['sign']) & ok
    joint=valid & (test[10]['pace']!=test[60]['pace'])
    acc={}
    preds={}
    results=[]
    for h in LENS:
        v=ref[h];o=test[h]
        use=v['ok']&keep
        y=v['delta']*np.sqrt(h/4)/v['vol'].clip(1.e-7)
        pairs=match(o)
        i,a,b,d=pairs.T
        pairs=pairs[ok[i,a]&ok[i,b]]
        row=dict(pool=MK[k],window=h,train=int(use.sum()),n=len(pairs),dates=len(np.unique(pairs[:,0])))
        for name,X in features.items():
            if X.ndim==3:X=X[:,:,None,:]
            p=np.stack([ridge(x[:len(tr)],x[len(tr):],y,use) for x in X.transpose(2,0,1,3)]).mean(0)
            row[name]=pair_accuracy(p,pairs)
            acc[h,name]=np.sign(p)==np.sign(o['delta'])
            preds[h,name]=p
        results.append(row)
    results.append(dict(pool=MK[k],window='conflict',train='',n=int(joint.sum()),dates=int(joint.any(1).sum()),
        **{name:float((acc[10,name]&acc[60,name])[joint].mean()*100) for name in features}))
    for lab,sign in [('up',1),('down',-1)]:
        sub=joint&(test[10]['sign']==sign)
        results.append(dict(pool=MK[k],window='conflict_'+lab,train='',n=int(sub.sum()),dates=int(sub.any(1).sum()),
            **{name:float((acc[10,name]&acc[60,name])[sub].mean()*100) for name in features}))
    print('PASS',k,results[1],results[3],flush=True)
    write(k+'_hidden.csv',results)
    np.savez_compressed(H/f'{k}_probe.npz',**{f'{h}_{m}':p for (h,m),p in preds.items()},mask=joint)
    return results
if __name__=='__main__':
    torch.set_num_threads(4)
    results=[]
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        results+=run(k)
        flush()
    if len(results)==18:write('hidden.csv',results)
