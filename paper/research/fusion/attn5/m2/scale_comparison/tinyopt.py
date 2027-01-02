"""Adam / AdamW for float32 parameters, non-fused single tensor updates. Avoids compiler imports on the low memory host."""
import torch, math
class Adam:
    def __init__(self, model, lr, decay=0.):
        self.params=[p for p in model.parameters() if p.requires_grad]
        self.lr=lr
        self.decay=decay
        self.state=[(torch.zeros_like(p),torch.zeros_like(p)) for p in self.params]
        self.stepnum=0
    def zero_grad(self):
        for p in self.params:
            p.grad=None
    @torch.no_grad()
    def step(self, clip=1.):
        if clip is not None:
            norm=torch.nn.utils.clip_grad_norm_(self.params,clip,error_if_nonfinite=True)
        self.stepnum+=1
        scale=-self.lr/(1.-.9**self.stepnum)
        divisor=(1.-.999**self.stepnum)**.5
        for p,(avg,sq) in zip(self.params,self.state):
            g=p.grad
            assert g is not None
            if self.decay: p.mul_(1.-self.lr*self.decay)
            avg.lerp_(g,1.-.9)
            sq.mul_(.999).addcmul_(g,g,value=1.-.999)
            p.addcdiv_(avg,(sq.sqrt()/divisor).add_(1.e-8),value=scale)
