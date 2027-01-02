"""Frozen Kronos-small, night17 one-close decoder. Same forecasts apply to every direction for a target."""
from temporal import *
sys.path.insert(0,str(BUNDLE/'code/Kronos-master'))
os.environ['HF_HUB_OFFLINE']='1'
from model.kronos import Kronos,KronosTokenizer,KronosPredictor,sample_from_logits
from safetensors.torch import load_file
NAME='Kronos'; W=BUNDLE/'weights/kronos_small'
CAND=[(1.,.9,5),(.6,.9,5),(.8,.95,5),(1.2,.9,5),(.7,.8,10),(1.,.95,10)]
def load():
 defs={}
 for cls,k in ((KronosTokenizer,'tokenizer'),(Kronos,'model')):
  path=next(W.glob(k+'_*'));cfg=json.loads((path/'config.json').read_text())
  model=cls(**cfg);model.load_state_dict(load_file(path/'model.safetensors'),strict=True);defs[k]=model.eval().cuda()
  log('loaded',path.name)
 return KronosPredictor(**defs,device='cuda:0')
def prep(p):
 with np.load(p.p/'tape.npz') as t:
  a=np.stack([t[k] for k in ('open','high','low','close','volume','amount')],axis=2)
 live=np.isfinite(a).all(2)&(a[:,:,:4]>0).all(2)&p.t['live']
 # No global backfill. For initial gaps use the first known close within that origin's window.
 a[~live]=np.nan
 ds=pd.DatetimeIndex(p.d)
 t=np.column_stack([ds.minute,ds.hour,ds.weekday,ds.day,ds.month]).astype('f4')
 return a.astype('f4'),t
def inputs(p,raw,stamps,day):
 ids=p.ids[day];x=raw[day-59:day+1,ids].transpose(1,0,2).copy()
 valid=np.isfinite(x[...,3]);missing=int((~valid).sum())
 if missing:
  index=np.arange(60)[None,:]
  prev=np.maximum.accumulate(np.where(valid,index,-1),axis=1)
  prev=np.where(prev<0,np.argmax(valid,1)[:,None],prev)
  c=x[np.arange(len(x))[:,None],prev,3]
  x[:,:,:4]=np.where(valid[:,:,None],x[:,:,:4],c[:,:,None]);x[:,:,4:]=np.nan_to_num(x[:,:,4:])
 assert np.isfinite(x).all()
 mc=x.mean(1,keepdims=True);sd=x.std(1,keepdims=True)+1e-5
 seq=np.clip((x-mc)/sd,-5,5)
 return seq,mc[:,0,3],sd[:,0,3],x[:,-1,3],stamps[day-59:day+1],missing
@torch.inference_mode()
def run(net,x,t,param,seed,ctx=None):
 n=len(x);temp,p,samples=param
 if ctx is None:
  xx=torch.as_tensor(x,device='cuda');stamp=torch.as_tensor(t,device='cuda')[None].expand(n,-1,-1)
  a,b=net.tokenizer.encode(xx,half=True)
  logits,context=net.model.decode_s1(a,b,stamp)
  ctx=(a,b,logits[:,-1,:].contiguous(),context)
 a,b,logits,context=ctx
 def rep(v):return v.repeat_interleave(samples,dim=0)
 torch.cuda.manual_seed(seed)
 one=sample_from_logits(rep(logits),temperature=temp,top_k=0,top_p=p,sample_logits=True)
 next_logits=net.model.decode_s2(rep(context),one)[:,-1,:]
 two=sample_from_logits(next_logits,temperature=temp,top_k=0,top_p=p,sample_logits=True)
 tokens=[torch.cat((rep(a),one),1),torch.cat((rep(b),two),1)]
 y=net.tokenizer.decode(tokens,half=True)[:,-1,3].reshape(n,samples)
 return y.mean(1).float().cpu().numpy(),ctx
def simulate(net,p,ph,par,raw,times):
 # Reuse deterministic input states, but draw the same samples as a separate decoder for each candidate.
 preds=[[] for _ in par];start=time.perf_counter();gap=0
 for j,i in enumerate(p.step(ph)):
  x,mu,sig,base,t,miss=inputs(p,raw,times,i);gap+=miss
  for left in range(0,len(x),64):
   sl=slice(left,left+64);ctx=None
   for g,(ix,seed) in enumerate(par):
    random_id=seed*1000000+int(i)*100+left//64
    adj,ctx=run(net,x[sl],t,CAND[ix],random_id,ctx)
    pred=(adj*sig[sl]+mu[sl])/base[sl]-1.
    assert np.isfinite(pred).all()
    preds[g].append(pred)
  if j%25==0:log(NAME,p.key,ph,j+1,round(time.perf_counter()-start,1),'s')
 log('bar history fills',p.key,ph,gap)
 return [np.concatenate(x) for x in preds]
def check(net,p,raw,times):
 i=p.step('val')[0]
 x,mu,sig,base,t,miss=inputs(p,raw,times,i)
 seed_all(17);par=CAND[0]
 orig=net.generate(x[:8],np.repeat(t[None],8,0),np.repeat(times[i+1:i+2][None],8,0),1,par[0],0,par[1],par[2],False)
 b,_=run(net,x[:8],t,par,17)
 gap=abs(orig[:,-1,3]-b)
 log('generation equivalence',gap.mean(),gap.max())
 assert gap.max()<1e-3
def compute(net,p):
 if (path_of(NAME,'frozen',p.key)/'complete.json').exists():return
 path=path_of(NAME,'frozen',p.key);raw,times=prep(p)
 if not (path/'lock.json').exists():
  pred=simulate(net,p,'val',[(j,17) for j in range(len(CAND))],raw,times)
  trial=[dict(index=j,params=CAND[j],loss=decode_val(p,z),epoch=0) for j,z in enumerate(pred)]
  ix=min(trial,key=lambda a:a['loss'])['index']
  save_scores(NAME,'frozen',p,'val',17,pred[ix]);lock_model(NAME,'frozen',p,trial)
 ix=json.loads((path/'lock.json').read_text())['best']['index']
 for phase in ('year','ext'):
  if (path/(phase+'_43.npy')).exists():continue
  out=simulate(net,p,phase,[(ix,q) for q in SEEDS],raw,times)
  for s,z in zip(SEEDS,out):save_scores(NAME,'frozen',p,phase,s,z)
 complete(NAME,'frozen',p)
 from allocate import runlearn
 runlearn(NAME,'frozen',p)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--tgt',nargs='+',default=list(POOLS));a.add_argument('--check',action='store_true');b=a.parse_args()
 device();seed_all(17)
 net=load()
 for k in b.tgt:
  p=Pool(k)
  if b.check:check(net,p,*prep(p));break
  compute(net,p);del p;gc.collect()
