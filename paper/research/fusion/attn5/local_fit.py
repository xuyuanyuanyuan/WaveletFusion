"""Train the locked WaveletFusion baseline and three attention extensions."""
from pathlib import Path
import sys, gc, time
D = Path(__file__).resolve().parent
ROOT = D.parent
sys.path.insert(0, str(ROOT/'three_local'))
import run as env
import train
from network import statehash, export, DEV, ts
from bridge import sha, dump, save, log, np, SEEDS, json
import torch
from router import get_panel
from tinyopt import Adam
import math
F = D/'fits'
R = D/'results'
for folder in (F, R):
    folder.mkdir(parents=True,exist_ok=True)
def flush():
    gc.collect()
    torch.cuda.empty_cache()

def batches(n, rng):
    ids=np.array_split(rng.permutation(n),math.ceil(n/20))
    rng.shuffle(ids)
    return ids

def basefit(k,pp,sd):
    torch.manual_seed(sd)
    rng=np.random.default_rng(sd)
    net=train.Gate('local').to(DEV)
    net.matmul_memory=True
    opt=Adam(net,.005,.002)
    for e in range(4):
        losses=[]
        for ids in batches(len(pp.x),rng):
            idx=ts(ids,torch.long)
            opt.zero_grad()
            loss=net.fit_loss(pp.x[idx],pp.raw[idx],pp.y[idx],pp.mask[idx])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        log(k,sd,'epoch',e+1,float(torch.stack(losses).mean()))
    return net.eval(),float(torch.stack(losses).mean())

def fit(k, mode):
    start=time.perf_counter()
    pp=get_panel(k,'year',True,5)
    nets=[]
    log('training',k,mode,pp.x.shape,pp.exit)
    for sd in SEEDS:
        path=F/f'{k}_{mode}_{sd}.npz'
        if path.with_suffix('.json').exists() and path.exists() and mode!='M1':
            from extensions import Extended
            net=Extended(mode).to(DEV)
            with np.load(path) as f: net.load_state_dict({i:torch.from_numpy(f[i]) for i in f.files})
            rec=json.loads(path.with_suffix('.json').read_text('utf8'))
            assert statehash(net)==rec['hash'] and rec['exit']==pp.exit
            nets.append(net.eval())
            continue
        info={}
        if mode=='M1':
            net,loss=basefit(k,pp,sd)
            old,meta=train.load(k,'year','local',sd)
            info['old_hash']=statehash(old)
            info['retrained_equal']=statehash(net)==statehash(old)
            info['max_abs_delta']=max(float((v-old.state_dict()[key]).abs().max()) for key,v in net.state_dict().items())
            log('retrained',k,sd,info)
            info['loss_gap']=float(loss)-meta['loss']
            assert abs(info['loss_gap'])<.001
            del old
        else:
            from extensions import fit_attention
            net,loss,info=fit_attention(pp,sd,mode)
        nets.append(net)
        path=F/f'{k}_{mode}_{sd}.npz'
        export(net,path)
        dump(dict(pool=k,model=mode,seed=sd,train_days=len(pp.days),start=pp.days[0],last=pp.days[-1],
                  exit=pp.exit,hash=statehash(net),alpha=net.alpha().item(),loss=loss,
                  nparam=sum(a.numel() for a in net.parameters() if a.requires_grad),**info),path.with_suffix('.json'))
        log(k,mode,sd,round(loss,6),round(net.alpha().item(),6),round(time.perf_counter()-start,1))
    cutoff=pp.exit
    del pp
    flush()
    return cutoff,nets

@torch.no_grad()
def evaluate(k,mode,cutoff,nets):
    from bridge import Pool, dates, NS
    p=Pool(k)
    with np.load(p.p/'tape.npz') as f: p.t['amount']=f['amount']
    days=dates(p,'full')
    b=NS(p=p,days=days,shape=(len(days),p.row.shape[1]))
    parts=[p.step('year'),p.step('ext')]
    assert cutoff < b.p.d[b.days[0]]
    out={str(sd):np.zeros(b.shape) for sd in SEEDS}
    if mode=='M1':
        out.update({'locked'+str(sd):np.zeros(b.shape) for sd in SEEDS})
    if mode!='M1':
        out.update({'off'+str(sd):np.zeros(b.shape) for sd in SEEDS})
    for d in parts:
        sl=env.Slice(b.p,d)
        pp=env.panel_long(b.p,d)
        for sd,net in zip(SEEDS,nets):
            if mode!='M1':
                from extensions import score_ext
                z=score_ext(pp,sl,net,False)
                out['off'+str(sd)][d-b.days[0]]=score_ext(pp,sl,net,True)
            else:
                st=env.router_state(pp,sl,net)
                z=env.energy_score(st,'no_attention')
                del st
                old,_=train.load(k,'year','local',sd)
                st=env.router_state(pp,sl,old)
                out['locked'+str(sd)][d-b.days[0]]=env.energy_score(st,'no_attention')
                del st,old
            assert np.isfinite(z).all() and np.all(z[~sl.v]==0)
            out[str(sd)][d-b.days[0]]=z
        del pp
        flush()
    dest=R/f'{k}_{mode}.npz'
    save(dest,signal=b.p.d[b.days],trade=b.p.d[b.days+1],symbols=b.p.t['symbol'],**out)
    log('saved',dest.name,sha(dest))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('modes',nargs='+',choices=['M1','M2','M3','M4','M2mean','M2self','M3self'])
    parser.add_argument('--pools',default='ABC')
    args=parser.parse_args()
    log(DEV,torch.__version__,torch.cuda.get_device_name(0) if DEV=='cuda' else 'CPU')
    if DEV=='cpu': torch.set_num_threads(5)
    for mode in args.modes:
        for k in args.pools:
            cutoff,nets=fit(k,mode)
            evaluate(k,mode,cutoff,nets)
            del nets
            flush()
