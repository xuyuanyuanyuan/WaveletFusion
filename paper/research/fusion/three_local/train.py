"""Reproduce the local (no cross-scale attention) model and train matched memory controls. Single-pool fits only."""
from pathlib import Path
import sys,os,gc,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from update_long import Historical,HistoryBook,Slice,panel_long,context_new
from chrono import dayset
import router as r
from router import get_panel,Gate,fit_gate,ts,get_gate
from bridge import Pool,VIZ,SEEDS,save,write,dump,log,sha,json,np,pd
import torch
from network import DEV,export,statehash
ALLOW=('local','instant','average','exponential','power75')
def kernel(name,device):
    if name=='power75':return r.weights(torch.tensor(.75,device=device),96,device)
    j=torch.arange(96,dtype=torch.float32,device=device)
    if name=='average':return torch.ones_like(j)/96
    if name=='exponential':
        # Fixed 96-point truncated exponential with the same first moment as the power law at .75.
        age=np.arange(96,dtype=float)
        w=np.diff(np.arange(97,dtype=float)**.75)/96.**.75
        lo=0.;hi=1.
        for _ in range(60):
            mid=(hi+lo)*.5
            t=np.exp(-mid*age)
            if t@age/t.sum()>w@age:lo=mid
            else:hi=mid
        return (-j*mid).softmax(0)
    raise ValueError(name)

class Control(Gate):
    def __init__(self,mode):
        super().__init__('local')
        self.mode=mode
        self.order.requires_grad_(False)
        assert mode in ALLOW[1:]
    def pooled(self,x):
        scale=self.center.expand_as(x[...,0])
        z=self.encoder(torch.cat([x,scale[...,None]],-1))
        now=z[:,95:]
        if self.mode=='instant':mem=now
        else:
            age=kernel(self.mode,x.device)
            u=z.permute(0,2,3,1).contiguous()
            n=u.shape[-1]-95
            mat=torch.nn.functional.pad(age.flip(0),(n-1,n-1)).unfold(0,u.size(-1),1).flip(0)
            val=u.flatten(0,2)@mat.T
            mem=val.view(*u.shape[:3],-1).permute(0,3,1,2)
        logits=self.read(torch.cat((now,mem),-1)).transpose(-2,-1)+self.global_logits
        p=logits.softmax(-1)
        aux=self.aux((p.mean(2).unsqueeze(-1)*now).sum(2)).squeeze(-1)
        return p,aux

def make(mode,k,pp,sd):
    assert k in ('A','B','C') and mode in ALLOW
    previous=r.Gate
    try:
        if mode!='local':r.Gate=Control
        for net,ep,loss in fit_gate(k,{k:pp},mode,sd,4,20,.005):pass
    finally:r.Gate=previous
    assert ep==4 and not net.cross.weight.requires_grad and net.cross.weight.grad is None
    assert net.order.requires_grad==(mode=='local')
    if mode=='local':assert net.order.grad is not None
    return net.eval(),float(loss)
def file(k,ph,mode,sd):
    return HERE/'fits'/str(ph)/f'{k}_{mode}_{sd}.npz'
def load(k,ph,mode,sd):
    path=file(k,ph,mode,sd)
    net=(Gate('local') if mode=='local' else Control(mode)).to(DEV)
    with np.load(path,allow_pickle=False) as a:
        net.load_state_dict({key:torch.from_numpy(a[key]) for key in a.files})
    net.eval()
    rec=json.loads(path.with_suffix('.json').read_text('utf8'))
    assert rec['state']==statehash(net) and rec['program']==sha(Path(__file__)) and rec['seed']==sd
    assert rec['pool']==k and str(rec['phase'])==str(ph) and rec['mode']==mode
    return net,rec
def days_for(k,ph,old):
    if old is not None:
        signal=old.dates(int(ph),int(ph))[0]
        cut=int(signal-1)
        train=np.arange(cut-20-420,cut-20)
        assert train[0]>=339 and train[-1]+21==cut
        return panel_long(old,train,cut),old.d[signal]
    pp=get_panel(k,ph,True,5)
    p=Pool(k)
    return pp,p.d[dayset(p,ph)[0]]
def train_split(k,ph,old=None,variants=ALLOW):
    if all(file(k,ph,m,sd).with_suffix('.json').is_file() for m in variants for sd in SEEDS):
        for m in variants:
            for sd in SEEDS:load(k,ph,m,sd)
        return
    pp,origin=days_for(k,ph,old)
    assert str(pp.exit)<str(origin),(ph,pp.exit,origin)
    for m in variants:
        for sd in SEEDS:
            path=file(k,ph,m,sd)
            if path.with_suffix('.json').exists():
                load(k,ph,m,sd);continue
            net,loss=make(m,k,pp,sd)
            check=None
            if m=='local' and ph in ('year','val'):
                ref=VIZ/'gates'/ph/f'{k}_local_{sd}_4_lag5.npz'
                given=json.loads(ref.with_suffix('.json').read_text('utf-8'))[-1]
                assert given['max_exit']==str(pp.exit) and given['seed']==sd
                check=given['hash']==statehash(net)
                print(k,ph,m,sd,'existing tensors match',check,flush=True)
                assert check
            export(net,path)
            rec=dict(pool=k,phase=str(ph),mode=m,seed=sd,num=len(pp.days),start=str(pp.days[0]),end=str(pp.days[-1]),
                last_exit=str(pp.exit),signal=str(origin),program=sha(Path(__file__)),state=statehash(net),matched=check,loss=loss,
                alpha=float(net.alpha().item()) if m=='local' else (.75 if m=='power75' else None),cross_disabled=True)
            dump(rec,path.with_suffix('.json'))
            assert load(k,ph,m,sd)[1]==rec
        print('done',k,ph,m,round(loss,5),flush=True)
    del pp;gc.collect();torch.cuda.empty_cache()
def run():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=('strict','history','recent','all'))
    p.add_argument('--modes',nargs='+',choices=ALLOW,default=list(ALLOW))
    p.add_argument('--pools',nargs='+',choices=list('ABC'),default=list('ABC'))
    a=p.parse_args()
    print('begin',a,DEV,flush=True)
    if a.part in ('all','strict','recent'):
        phases=['year'] if a.part=='strict' else ['year','val','24a','24b']
        for ph in phases:
            for k in a.pools:train_split(k,ph,None,a.modes)
    if a.part in ('all','history'):
        for k in a.pools:
            p=Historical(k)
            for year in range(2017,2024):train_split(k,str(year),p,a.modes)
            del p;gc.collect()
if __name__=='__main__':run()
