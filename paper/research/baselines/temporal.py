"""Night return models on daily PIT inputs. Keep the Qlib classes and upstream model blocks."""
from learnbase import *
import torch, math,ast,importlib.util,argparse,copy,shutil,ctypes
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace
BUNDLE=Path(os.environ.get('HSMM_BUNDLE',HERE.parent/'upstream'))
UP=BUNDLE/'code/research/return-baselines/upstream'
PR=BUNDLE/'code/research/factor-baselines/PRISM-VQ'
QL=HERE/'vendor/qlib/contrib/model'
def import_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def qlib_class(filename,names):
 # Extract only standalone torch modules from Qlib. Avoid initialization of data providers.
 src=QL/('pytorch_'+filename+'.py');s=src.read_text('utf8')
 scope=dict(math=math,nn=nn,torch=torch,np=np)
 body=[u for u in ast.parse(s).body if isinstance(u,ast.ClassDef) and u.name in names]
 assert len(body)==len(names)
 exec(compile(ast.Module(body=body,type_ignores=[]),str(src),'exec'),scope)
 return scope[names[-1]]
def seed_all(x):
 np.random.seed(x);random.seed(x);torch.manual_seed(x);torch.cuda.manual_seed_all(x)
def device():
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 torch.backends.cudnn.benchmark=False
 if not torch.cuda.is_available():raise OSError('CUDA unavailable')
 log('GPU',torch.cuda.get_device_name(),'free GB',round(torch.cuda.mem_get_info()[0]/1e9,2))
 assert torch.cuda.mem_get_info()[0]>1.9e9
def decode_val(p,z):
 d,j,y=val_arrays(p);ok=np.isfinite(y)
 a=np.bincount(d[ok],weights=(z[ok].astype('f8')-y[ok])**2);b=np.bincount(d[ok])
 return float((a[b>0]/b[b>0]).mean())
class XBank:
 def __init__(self,pools):
  self.pools=pools
  total=sum(len(p.X) for p in pools.values())+1
  self.X=torch.zeros((total,101),device='cuda')
  self.I=torch.zeros((total,60),device='cuda',dtype=torch.int32)
  self.Y=torch.zeros(total,device='cuda');self.map={};self.daily={};off=1
  for k,p in pools.items():
   row=np.where(p.row>=0,p.row+off,0).astype('i4')
   self.map[k]=row;self.daily[k]=[]
   for i in range(0,len(p.X),8192):
    j=min(len(p.X),i+8192)
    self.X[off+i:off+j].copy_(torch.from_numpy(p.X[i:j].copy()))
   for ix in range(p.fst,p.n,100):
    d,j=xy_index(p,np.arange(ix,min(p.n,ix+100)),False)
    loc=row[d,j];a,b=int(loc[0]),int(loc[-1])+1
    assert np.all(np.diff(loc)==1)
    self.I[a:b].copy_(torch.from_numpy(row[d[:,None]+np.arange(-59,1),j[:,None]]))
    self.Y[a:b].copy_(torch.from_numpy(p.y[d,j]))
   self.daily[k]=[torch.as_tensor(row[i,p.ids[i]],device='cuda') for i in range(p.n)]
   off+=len(p.X)
  self.S=torch.zeros_like(self.X)
  self.valid={k:torch.cat([self.daily[k][i] for i in p.step('val')]) for k,p in pools.items()}
 def index(self,s,phase):
  return torch.cat([self.daily[k][i] for k in s for i in self.pools[k].train(phase)])
 def normalization(self,s,phase):
  sel=self.index(s,phase);sel=sel[torch.isfinite(self.Y[sel])];self.train=sel
  y=self.Y[sel];self.ym=y.mean();self.ys=y.std(correction=0)
  # Each lag occurrence is counted independently, including neutral zero for unavailable lags.
  counts=torch.zeros(len(self.X),device='cuda',dtype=torch.float32)
  for chunk in sel.split(32768):
   v=self.I[chunk].reshape(-1).long();counts.scatter_add_(0,v,torch.ones_like(v,dtype=torch.float32))
  w=counts/float(60*len(y));mu=w@self.X
  moment=torch.zeros(101,device='cuda')
  for x,f in zip(self.X.split(30000),w.split(30000)):moment+=f@((x-mu)**2)
  sd=moment.sqrt();sd[sd<1e-9]=1.
  self.S.copy_(self.X);self.S.sub_(mu);self.S.div_(sd)
  self.mu=mu;self.sd=sd
 def Xat(self,i,raw=False):
  return (self.X if raw else self.S)[self.I[i]]
 def alldays(self,s,phase):
  return sorted([(k,int(i)) for k in s for i in self.pools[k].train(phase)],key=lambda ix:(self.pools[ix[0]].d[ix[1]],ix[0]))
class QNet(nn.Module):
 def __init__(self,name):
  super().__init__();self.name=name
  if name=='MLP':self.net=qlib_class('nn',['Net'])(6060,1,layers=(256,128),act='LeakyReLU')
  if name=='LSTM':self.net=qlib_class('lstm',['LSTMModel'])(d_feat=101,hidden_size=64,num_layers=2,dropout=.1)
  if name=='Transformer':self.net=qlib_class('transformer',['PositionalEncoding','Transformer'])(d_feat=101,d_model=64,nhead=4,num_layers=2,dropout=.1,device='cuda')
  if name=='PatchTST':
   sys.path.insert(0,str(UP/'PatchTST/PatchTST_self_supervised'))
   from src.models.patchTST import PatchTST
   self.net=PatchTST(c_in=101,target_dim=1,patch_len=10,stride=10,num_patch=6,n_layers=3,d_model=128,n_heads=8,d_ff=256,dropout=.1,head_type='regression')
 def forward(self,x):
  if self.name=='PatchTST':return self.net(x.unfold(1,10,10)).reshape(-1)
  return self.net(x.transpose(1,2).reshape(len(x),-1)).reshape(-1)
class Tri(nn.Module):
 # Batched equivalent of the StockMixer author's growing sequence of linear rows.
 def __init__(self,m):
  super().__init__();d=m.time_step
  self.w=nn.Parameter(torch.stack([F.pad(v.weight[0],(0,d-i-1)) for i,v in enumerate(m.triU)]))
  self.b=nn.Parameter(torch.cat([v.bias for v in m.triU]))
  self.register_buffer('mask',torch.tril(torch.ones(d,d)))
 def forward(self,x):return F.linear(x,self.w*self.mask,self.b)
class SM(nn.Module):
 def __init__(self):
  super().__init__()
  sm=import_module('stockmixer_native',UP/'StockMixer/src/model.py')
  self.net=sm.StockMixer(stocks=512,time_steps=60,channels=101,market=20,scale=3)
  self.net.mixer.scale_mix_layer=sm.Mixer2dTriU(30,101)
  self.net.time_fc=nn.Linear(150,1);self.net.time_fc_=nn.Linear(150,1)
  self.loss=sm.get_loss
  for k,m in list(self.net.named_modules()):
   if isinstance(m,sm.TriU):
    parent,last=k.rsplit('.',1)
    setattr(self.net.get_submodule(parent),last,Tri(m))
 def forward(self,x):
  n=len(x);assert n<=512
  return self.net(F.pad(x,(0,0,0,0,0,512-n)))[:n].reshape(-1)
GRID={
 'MLP':[(.0003,1024,.01),(.001,1024,0.),(.0001,512,.001),(.003,512,0.),(.0005,2048,.03),(.0015,1024,.01),(.00005,1024,.05),(.0001,2048,0.)],
 'LSTM':[(.0003,1024,.01),(.001,1024,0.),(.0001,512,.001),(.003,512,0.),(.0005,2048,.03),(.0015,1024,.01)],
 'Transformer':[(.0003,768,.01),(.001,768,0.),(.0001,512,.001),(.003,512,0.),(.0005,1024,.03),(.0015,1024,.01)],
 'PatchTST':[(.0003,256,.01),(.001,256,0.),(.0001,256,.001),(.003,128,0.)],
 'StockMixer':[(.0003,1,.01,.1),(.001,1,0.,.1),(.003,1,0.,.1),(.0005,1,.001,.01),(.0001,1,.001,.25)]}
LIMIT={'MLP':(32,6),'LSTM':(20,5),'Transformer':(16,4),'PatchTST':(9,3),'StockMixer':(13,4)}
CONTINUE_CAP={'Transformer','PatchTST'}
def run_forward(net,bx,idx,name):
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(name in ['Transformer','PatchTST'])):
  return net(bx.Xat(idx)).float()
def epoch(net,bx,src,phase,name,params,opt,rng):
 net.train();losses=[];mixer=name=='StockMixer'
 if mixer:
  batches=bx.alldays(src,phase);rng.shuffle(batches)
 else:
  ri=torch.randperm(len(bx.train),device='cuda')
  batches=list(bx.train[ri].split(params[1]))
  if len(batches[-1])==1:batches[-2:]=[torch.cat(batches[-2:])]
 for b in batches:
  opt.zero_grad(set_to_none=True)
  if mixer:
   k,i=b;idx=bx.daily[k][i];y=bx.Y[idx][:,None]
   pred=net(bx.Xat(idx))[:,None]
   loss=net.loss(pred,y.nan_to_num(),torch.ones_like(y),torch.isfinite(y).float(),len(y),params[3])[0]
  else:
   pred=run_forward(net,bx,b,name)
   loss=F.mse_loss(pred,(bx.Y[b]-bx.ym)/bx.ys)
  loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True);opt.step()
  losses.append(loss.detach())
 return float(torch.stack(losses).mean())
@torch.inference_mode()
def infer(net,bx,p,phase,name,params):
 net.eval();days=p.step(phase);ids=[bx.daily[p.key][i] for i in days]
 if name=='StockMixer':pred=torch.cat([net(bx.Xat(a))-1. for a in ids])
 else:
  batch=1024 if name!='PatchTST' else 192
  pred=torch.cat([run_forward(net,bx,a,name) for a in torch.cat(ids).split(batch)])*bx.ys+bx.ym
 return pred.cpu().numpy()
def runner(bx,name,s,ix,seed,phase,targets,saveepochs=None):
 par=GRID[name][ix];maxep,pat=LIMIT[name]
 seed_all(seed);rng=np.random.default_rng(seed)
 net=(SM() if name=='StockMixer' else QNet(name)).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=par[0],weight_decay=par[2],fused=True)
 info={p.key:dict(index=ix,params=par,loss=1e20,epoch=0,curve=[]) for p in targets}
 preds={}
 # A validation minimum at the last permissible epoch is right-censored.
 # Keep the same optimizer and continue those curves up to twice the nominal limit.
 for e in range(1,(2*maxep if phase=='val' else max(saveepochs.values()))+1):
  start=time.perf_counter();loss=epoch(net,bx,s,phase,name,par,opt,rng)
  if not np.isfinite(loss):raise ArithmeticError((name,s,ix,phase,e,loss))
  if phase=='val':
   for p in targets:
    row=info[p.key]
    if e-1-row['epoch']>=pat or (e>maxep and not row.get('extended',False)):continue
    z=infer(net,bx,p,'val',name,par)
    v=decode_val(p,z);row['curve'].append([loss,v]);assert np.isfinite(v)
    if v<row['loss']:
     row.update(epoch=e,loss=v);preds[p.key]=z
    if e==maxep:row['extended']=(row['epoch']==maxep and name in CONTINUE_CAP)
  else:
   for p in targets:
    if e==saveepochs[p.key]:
     for ph in ['year','ext']:save_scores(name,s,p,ph,seed,infer(net,bx,p,ph,name,par))
  if e==1 or e%4==0:log(name,s,phase,seed,ix,'ep',e,'loss',round(loss,6),'seconds',round(time.perf_counter()-start,2),'peakGB',round(torch.cuda.max_memory_allocated()/1e9,2))
  if phase=='val' and all((e>=maxep and not v.get('extended',False)) or e-v['epoch']>=pat for v in info.values()):break
 return info,preds
def train_source(bx,name,s):
 if done(name,s):return
 targets=[bx.pools[k] for k in DIRS[s]]
 root=LEARN/name/('trials_'+s);root.mkdir(exist_ok=True,parents=True)
 bx.normalization(s,'val')
 for ix in range(len(GRID[name])):
  f=root/(str(ix)+'.json')
  if f.exists():continue
  rows,preds=runner(bx,name,s,ix,17,'val',targets)
  for k,z in preds.items():np.save(root/(str(ix)+'_'+k+'.npy'),z)
  write_json(f,rows)
  log('candidate',name,s,ix,[(k,r['epoch'],round(r['loss'],9)) for k,r in rows.items()])
 groups={}
 for t in targets:
  rows=[json.loads((root/(str(ix)+'.json')).read_text())[t.key] for ix in range(len(GRID[name]))]
  best=lock_model(name,s,t,rows)
  save_scores(name,s,t,'val',17,np.load(root/(str(best['index'])+'_'+t.key+'.npy')))
  groups.setdefault(best['index'],{})[t.key]=best['epoch']
 bx.normalization(s,'year')
 for ix,epochs in groups.items():
  for seed in SEEDS:
   use=[bx.pools[k] for k in epochs if not (path_of(name,s,k)/('ext_'+str(seed)+'.npy')).exists()]
   if use:runner(bx,name,s,ix,seed,'year',use,epochs)
 for t in targets:complete(name,s,t)
 from housekeep import finish_trials
 finish_trials(name,s)
 log(name,s,'complete',shutil.disk_usage(HERE).free//1000000,'MB available')
def trial_test(bx,names):
 bx.normalization('A','val');seed_all(17)
 for name in names:
  net=(SM() if name=='StockMixer' else QNet(name)).cuda()
  a=bx.train[:80]
  out=run_forward(net,bx,a,name);out.square().mean().backward()
  assert out.shape==a.shape and torch.isfinite(out).all()
  log('smoke',name,len(a),'gradients',sum(p.grad is not None for p in net.parameters()))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--src',nargs='+',default=list(DIRS));a.add_argument('--model',nargs='+',default=list(GRID));a.add_argument('--check',action='store_true')
 args=a.parse_args()
 device()
 pools={k:Pool(k) for k in 'ABC'}
 bx=XBank(pools)
 if args.check:trial_test(bx,args.model)
 else:
  for name in args.model:
   for src in args.src:train_source(bx,name,src)
