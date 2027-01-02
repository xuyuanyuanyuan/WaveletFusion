"""Residual bidirectional attention on the two scale logits of WaveletFusion.
No label-dependent masks or cross-pool training. All queries end at t-5.
"""
import math
import torch
from torch import nn
from torch.nn import functional as fn
import numpy as np
from network import DEV, ts, weights
from router import Gate
from coherence import smooth96
from reliability import price
from bridge import log
from tinyopt import Adam

def branch_history(a, d):
    # 20 observations of the full scale vector; the extra endpoints are warmup only.
    return a[:,76:],d[:,76:]

class TimeCross(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(16,8,bias=False)
        self.k=nn.Linear(16,8,bias=False)
        self.v=nn.Linear(16,16,bias=False)
    def forward(self,a,b,uniform):
        # For every date i, the i+19th query reads b[i : i+20].
        q=self.q(a[:,19:])
        k=self.k(b).unfold(1,20,1)
        v=self.v(b).unfold(1,20,1).transpose(-1,-2)
        scores=(q.unsqueeze(-2)@k)/math.sqrt(8.)
        if uniform: scores=scores*0.
        u=(scores.softmax(-1)@v).squeeze(-2)
        return u

class ScaleCross(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(3,4,bias=False)
        self.k=nn.Linear(3,4,bias=False)
        self.v=nn.Linear(3,1,bias=False)
    def forward(self,a,b,uniform):
        # Each query uses its own scale, and reads all 16 scales of the opposite branch.
        q=self.q(a)
        k=self.k(b)
        v=self.v(b)
        scores=(q@k.transpose(-2,-1))*.5
        if uniform: scores=scores*0.
        u=(scores.softmax(-1)@v).squeeze(-1)
        return u

class Peers(nn.Module):
    """Per-date, within-pool dynamic graph. Off-diagonal attention is normalized over the current valid set."""
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(32,8,bias=False)
        self.k=nn.Linear(32,8,bias=False)
        self.v=nn.Linear(32,8,bias=False)
        self.proj=nn.Linear(8,32,bias=False)
    def forward(self,all_x,valid,ids):
        # all_x [T,N,32], no label required for peers
        q=self.q(all_x[:,ids])
        k=self.k(all_x)
        v=self.v(all_x)
        mask=(torch.arange(all_x.size(1),device=ids.device)[None]!=ids[:,None])
        ok=valid.T.bool().unsqueeze(1)&mask[None]
        scores=((q@k.transpose(1,2))/math.sqrt(8.)).masked_fill(~ok,-torch.inf)
        v=self.proj(scores.softmax(-1)@v)
        return v.transpose(0,1).unflatten(-1,(2,16))

class Extended(Gate):
    def __init__(self,mode):
        super().__init__('local')
        assert mode in ('M2','M3','M4','M2mean','M2self','M3self')
        self.variant=mode
        self.matmul_memory=True
        cls=TimeCross if mode.startswith('M2') else ScaleCross
        self.a_from_d=cls()
        self.d_from_a=cls()
        if mode=='M2mean':
            # No query/key path in the fixed 20-day cross-branch mean control.
            for att in (self.a_from_d,self.d_from_a):
                att.q.requires_grad_(False)
                att.k.requires_grad_(False)
        if mode=='M4': self.peers=Peers()
        self.ablation='active'
        self.peer_data=None
    def bind(self,pp):
        if self.variant=='M4':
            self.peer_data=(pp.x[:,95:,:,:2].flatten(-2).transpose(0,1).contiguous(),pp.valid)
            assert pp.valid.sum(0).min()>1
    def pooled(self,x):
        scale=self.center.expand_as(x[...,0])
        hidden=self.encoder(torch.cat([x,scale[...,None]],-1))
        now=hidden[:,95:]
        mem=smooth96(hidden,self.alpha())
        logits=self.read(torch.cat((now,mem),-1)).transpose(-2,-1)+self.global_logits
        if self.ablation!='off' or self.variant=='M4':
            a,d=x[...,0],x[...,1]
            if self.variant.startswith('M2'):
                left,right=branch_history(a,d)
            else:
                center=scale[:,95:]
                def token(z):
                    return torch.stack([z[:,95:],smooth96(z,self.alpha()),center],-1)
                left,right=token(a),token(d)
            flat=self.ablation=='uniform'
            if self.variant=='M2mean':
                # Identical V maps, no Q/K evaluation, independent of query contents.
                ca=self.a_from_d.v(right).unfold(1,20,1).mean(-1)
                cd=self.d_from_a.v(left).unfold(1,20,1).mean(-1)
            elif self.variant.endswith('self'):
                ca=self.a_from_d(left,left,flat)
                cd=self.d_from_a(right,right,flat)
            else:
                ca=self.a_from_d(left,right,flat)
                cd=self.d_from_a(right,left,flat)
            logits=logits+torch.stack([ca,cd],2)
        if self.variant=='M4' and self.ablation!='off':
            logits=logits+self.peers(*self.peer_data,self.ids)
        p=logits.softmax(-1)
        aux=self.aux((p.mean(2).unsqueeze(-1)*now).sum(2)).squeeze(-1)
        return p,aux

def fit_attention(pp,sd,mode):
    torch.manual_seed(sd)
    rng=np.random.default_rng(sd)
    net=Extended(mode).to(DEV)
    opt=Adam(net,.005,.002)
    tracked={k:p for k,p in net.named_parameters() if p.requires_grad and k.startswith(('a_from_d.','d_from_a.','peers.'))}
    initial={k:p.detach().clone() for k,p in tracked.items()}
    grads={k:0. for k in tracked}
    net.bind(pp)
    losses=[]
    for epoch in range(4):
        tasks=np.array_split(rng.permutation(len(pp.x)),math.ceil(len(pp.x)/20))
        rng.shuffle(tasks)
        loss_epoch=[]
        for ids in tasks:
            idx=ts(ids,torch.long)
            opt.zero_grad()
            # Match baseline updates exactly in sample count and order. Split for memory only.
            norm=pp.mask[idx].sum().clamp_min(1.)
            t=0.
            for j in idx.split(10 if mode!='M4' else 7):
                net.ids=j
                m=pp.mask[j]
                loss=net.fit_loss(pp.x[j],pp.raw[j],pp.y[j],m)*(m.sum()/norm)
                loss.backward()
                t+=float(loss.detach())
            for k,p in tracked.items():
                grads[k]=max(grads[k],float(p.grad.norm()))
            opt.step()
            loss_epoch.append(t)
        losses.append(np.mean(loss_epoch))
        log(pp.key,mode,sd,'epoch',epoch+1,round(losses[-1],7))
    delta={k:float((p.detach()-initial[k]).norm()) for k,p in tracked.items()}
    assert min(grads.values())>0 and min(delta.values())>0
    assert net.order.grad is not None and net.cross.weight.grad is None
    if mode=='M2mean':
        assert all(p.grad is None for name,p in net.named_parameters() if not p.requires_grad)
    net.peer_data=None
    return net.eval(),losses[-1],dict(max_grad=grads,weight_delta=delta,epoch_loss=losses)

@torch.no_grad()
def score_ext(pp,b,net,ablate=False):
    net.bind(pp)
    net.ablation=('off' if ablate is True else ablate if ablate else 'active')
    preds=[]
    for j in torch.arange(len(pp.x),device=DEV).split(10):
        net.ids=j
        p,_=net.pooled(pp.x[j])
        preds.append(p)
    net.peer_data=None
    net.ablation='active'
    lg=torch.cat(preds).clamp_min(1e-12).log()
    prior=net.global_logits
    diff=(lg-lg.mean(-1,keepdim=True))-(prior-prior.mean(-1,keepdim=True))
    h=smooth96(pp.x[...,2],net.alpha())
    z=price(pp,b,2*h+.5*diff[:,:,0],2*h+.5*diff[:,:,1],True)[0]
    return z
