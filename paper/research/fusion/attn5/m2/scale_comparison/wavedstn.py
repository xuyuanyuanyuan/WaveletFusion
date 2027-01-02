"""Compact, independent implementation of WaveDSTN (Entropy 28 548).
DWT is recomputed on each 20-day window. Time and graph blocks use only those inputs.
The GAT uses the separable additive logit in Eqs 9-13. A prefix sum evaluates
both sides of the LeakyReLU threshold exactly without storing NxN edge arrays.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def haar(r):
    # One level, length 20. Both inverse paths together recover r.
    low=r.unflatten(-1,(-1,2)).mean(-1,keepdim=True).expand(-1,-1,2).reshape_as(r)
    return low,r-low

class Temporal(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm1=nn.LayerNorm(d)
        self.norm2=nn.LayerNorm(d)
        self.mix=nn.Parameter(torch.zeros(5,d))
        self.rkv=nn.Parameter(torch.empty(3,d,d))
        self.rk=nn.Parameter(torch.empty(2,d,d))
        self.wo=nn.Linear(d,d,bias=False)
        self.wv=nn.Linear(d,d,bias=False)
        nn.init.uniform_(self.rkv,-d**-.5,d**-.5)
        nn.init.uniform_(self.rk,-d**-.5,d**-.5)
        self.w=nn.Parameter(torch.linspace(-4.,-1.,d))
        self.u=nn.Parameter(torch.zeros(d))
        self.register_buffer('t',torch.arange(20,dtype=torch.float32)[:,None,None])
        self.drop=nn.Dropout(.2)
    @staticmethod
    def shift(x,mix,weight):
        last=F.pad(x[:-1],(0,0,0,0,1,0))
        y=torch.lerp(last.unsqueeze(0),x.unsqueeze(0),mix[:,None,None])
        return (y.flatten(1,2)@weight).view(len(mix),*x.shape).unbind(0)
    def forward(self,x):
        # [time, concatenated two paths and stocks, d]
        mix=self.mix.sigmoid()
        r,k,v=self.shift(self.norm1(x),mix[:3],self.rkv)
        # Factoring exp(+t*w) out of numerator and denominator of Eq 6.
        w=F.softplus(self.w)
        p=(k.clamp(-12,12)+self.t*w).exp()
        new=p*(self.u-w).exp()
        den=F.pad(p[:-1].cumsum(0),(0,0,0,0,1,0))+new
        num=F.pad((p[:-1]*v[:-1]).cumsum(0),(0,0,0,0,1,0))+new*v
        x=x+self.drop(self.wo(r.relu().square()*(num/den)))
        r,k=self.shift(self.norm2(x),mix[3:],self.rk)
        return x+self.drop(r.relu().square()*self.wv(k.relu().square()))

def graph_pool(q,k,v,mask):
    # q,k [graphs, stocks]. W[h_i || h_j] can be factored into q_i+k_j.
    # Non-neighbors all get weight zero, including stock i itself.
    order=torch.argsort(k,dim=-1)
    s=k.gather(1,order)
    lookup=torch.searchsorted(s.detach().contiguous(),-q.detach().contiguous())
    u=torch.cat((v,torch.ones_like(q).unsqueeze(-1)),-1)
    u=u*mask.unsqueeze(-1)
    z=u.gather(1,order.unsqueeze(-1).expand_as(u))
    def weighted(slope,left):
        a=z*torch.exp(s*slope).unsqueeze(-1)
        # Left is k_j < -q_i. Right is the remaining range.
        if left:
            accum=F.pad(a.cumsum(1),(0,0,1,0))
        else:
            accum=F.pad(a.flip(1).cumsum(1).flip(1),(0,0,0,1))
        return accum.gather(1,lookup.unsqueeze(-1).expand_as(z))*torch.exp(q*slope).unsqueeze(-1)
    total=weighted(.2,True)+weighted(1.,False)
    total=total-u*F.leaky_relu(q+k,.2).exp().unsqueeze(-1)
    return total[...,:-1]/total[...,-1:].clamp_min(1.e-6)

class Graph(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.qk=nn.Linear(d,2*heads,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        self.norm=nn.LayerNorm(d)
    def forward(self,x,mask):
        t,n,d=x.shape
        h=self.heads
        a=self.norm(x)
        q,k=self.qk(a).reshape(t,n,2,h).permute(2,0,3,1).reshape(2,t*h,n).unbind(0)
        v=self.v(a).reshape(t,n,h,-1).transpose(1,2).reshape(t*h,n,-1)
        valid=mask[:,None].expand(t,h,n).reshape(t*h,n)
        y=graph_pool(q,k,v,valid).sigmoid()
        y=y.view(t,h,n,-1).transpose(1,2).reshape(t,n,d)
        return x+y

class Cross(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.q=nn.Linear(d,d,bias=False)
        self.kv=nn.Linear(d,2*d,bias=False)
    def forward(self,a,b):
        k,v=self.kv(b).chunk(2,-1)
        w=(self.q(a)@k.transpose(1,2))/math.sqrt(k.shape[-1])
        return w.softmax(-1)@v

class WaveDSTN(nn.Module):
    def __init__(self,d=16,heads=2,depth=1):
        super().__init__()
        self.trend=nn.Linear(159,d)
        self.detail=nn.Linear(159,d)
        self.blocks=nn.ModuleList([Temporal(d) for _ in range(depth)])
        self.graph=Graph(d,heads)
        self.lh=Cross(d)
        self.hl=Cross(d)
        self.final=nn.Linear(d,d,bias=False)
        self.out=nn.Linear(d,1)
    def forward(self,alpha,returns,valid):
        # [batch,stock,20,158] through the decision close
        batch,count=returns.shape[:2]
        alpha=alpha.flatten(0,1)
        returns=returns.flatten(0,1)
        lo,hi=haar(returns)
        p=self.trend(torch.cat((alpha,lo[...,None]),-1))
        q=self.detail(torch.cat((alpha,hi[...,None]),-1))
        x=torch.cat((p,q),0).transpose(0,1).contiguous()
        for block in self.blocks:x=block(x)
        t,n,d=x.shape
        x=x.view(t,2,batch,count,d).flatten(0,2)
        mask=valid.permute(2,0,1)[:,None].expand(t,2,batch,count).flatten(0,2)
        a,b=self.graph(x,mask).view(t,2,n//2,d).permute(1,2,0,3).unbind(0)
        z=self.lh(a,b)+self.hl(b,a)
        w=(z@self.final(z[:,-1]).unsqueeze(-1)).softmax(1)
        return self.out((z*w).sum(1)).reshape(batch,count)
