"""Daily regression adaptations. All scales are computed inside each historical input."""
import torch,math
from torch import nn
from torch.nn import functional as F
class MultiWave(nn.Module):
    """Two-level Haar DWT. Separate masked GRUs, plus a raw-input GRU, linear fusion.
    RawOnly uses the same raw GRU and mask, without the DWT branches.
    """
    def __init__(self,raw=False):
        super().__init__()
        self.raw=raw
        count=1 if raw else 4
        self.mask=nn.Parameter(torch.ones(count,159))
        self.blocks=nn.ModuleList(nn.GRU(159,16,batch_first=True) for i in range(count))
        self.head=nn.Linear(count*16,1)
    def forward(self,x,r,v):
        a=torch.cat((x,r.unsqueeze(-1)),dim=-1).flatten(0,1)
        seq=[a]
        if not self.raw:
            for layer in range(2):
                u,w=a[:,::2],a[:,1::2]
                seq.append((u-w)/math.sqrt(2))
                a=(u+w)/math.sqrt(2)
            seq.append(a)
        features=[block(s*self.mask[i].relu())[1][0] for i,(block,s) in enumerate(zip(self.blocks,seq))]
        return self.head(torch.cat(features,1)).reshape(r.shape[:2])
    def reg(self):return 1e-5*self.mask.relu().sum()
def mlp(n,m):
    return nn.Sequential(nn.Linear(n,m),nn.GELU(),nn.Linear(m,m))
class PDM(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.down=nn.ModuleList([mlp(20,10),mlp(10,5)])
        self.up=nn.ModuleList([mlp(10,20),mlp(5,10)])
        self.ff=nn.Sequential(nn.Linear(d,d*2),nn.GELU(),nn.Linear(d*2,d))
    def forward(self,xs):
        trends=[F.avg_pool1d(F.pad(a,(2,2),mode='replicate'),5,1) for a in xs]
        seasonal=[a-b for a,b in zip(xs,trends)]
        for i in (0,1):seasonal[i+1]=seasonal[i+1]+self.down[i](seasonal[i])
        for i in (1,0):trends[i]=trends[i]+self.up[i](trends[i+1])
        return [a+self.ff((s+t).transpose(1,2)).transpose(1,2) for a,s,t in zip(xs,seasonal,trends)]
class TimeMixer(nn.Module):
    """Multivariate embedding, two PDM blocks, scale-specific heads and additive FMM."""
    def __init__(self,d=16):
        super().__init__()
        self.embed=nn.Conv1d(159,d,3,padding=1,padding_mode='replicate',bias=False)
        self.stack=nn.Sequential(PDM(d),PDM(d))
        self.heads=nn.ModuleList(nn.Linear(n,1) for n in (20,10,5))
        self.out=nn.Linear(d,1)
    def forward(self,x,r,v):
        a=torch.cat((x,r.unsqueeze(-1)),dim=-1).flatten(0,1).transpose(1,2)
        scales=[a,F.avg_pool1d(a,2),F.avg_pool1d(a,4)]
        z=self.stack([self.embed(s) for s in scales])
        return sum(self.out(head(t).squeeze(-1)) for t,head in zip(z,self.heads)).reshape(r.shape[:2])
