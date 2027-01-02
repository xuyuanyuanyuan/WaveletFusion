"""Same 6060 features as tree17 with bounded GPU quantile batches and 10 validated settings."""
from xgb_night import *
import torch
from temporal import device
import xgboost.data as xd
import time
# Array interface wrapper for contiguous float32 Torch buffers. No conversions, shape and dtype validated.
class DeviceView:
 def __init__(self,x):
  assert x.is_contiguous() and x.is_cuda and x.dtype==torch.float32
  self.x=x;self.dtype=np.dtype('float32');self.shape=tuple(x.shape);self.ndim=x.ndim
  self.__cuda_array_interface__=x.__cuda_array_interface__
transform=xd._transform_cupy_array
def cv(a):
 if isinstance(a,DeviceView):return a
 return transform(a)
xd._transform_cupy_array=cv
def free():
 torch.cuda.synchronize()
 return round(torch.cuda.mem_get_info()[0]/1.e9,2)
class Iter(xgb.DataIter):
 def __init__(self,fit,phase,is_val,bsize=2048):
  super().__init__(release_data=True)
  self.parts=[];self.n=0;nd=0;self.ref=None
  for p in fit:
   a=p.step('val')[:-1] if is_val else p.train(phase)
   d,j=xy_index(p,a);y=p.y[d,j]
   w=1/np.bincount(d)[d]
   for st in range(0,len(d),bsize):
    ix=slice(st,st+bsize);self.parts.append((p,d[ix],j[ix],y[ix],w[ix]))
   self.n+=len(d);nd+=len(a)
  self.norm=self.n/nd;self.reset()
 def reset(self):
  self.i=0;self.ref=None
 def next(self,input_data):
  if self.i>=len(self.parts):return False
  p,d,j,y,w=self.parts[self.i]
  mat=torch.from_numpy(batch_np(p,d,j)).cuda()
  self.ref=DeviceView(mat);self.i+=1
  input_data(data=self.ref,label=y,weight=(w*self.norm).astype('f4'))
  return True
def sketch(fit,phase):
 # Streaming all 6060 columns into a single CUDA quantile sketch requires more memory
 # than this card. Estimate split thresholds with a fixed date-balanced training-only
 # sample. All labeled rows are still used for fitting and for calculating the losses.
 rng=np.random.default_rng(17)
 elig=[(p,i) for p in fit for i in p.train(phase)]
 rows=[]
 for h in rng.integers(len(elig),size=4096):
  p,i=elig[h];ids=p.ids[i];valid=ids[np.isfinite(p.y[i,ids])]
  rows.append((p.key,i,rng.choice(valid)))
 x=np.empty((4096,6060),dtype='f4')
 j=0
 for p in fit:
  d=np.array([(i,k) for key,i,k in rows if key==p.key],dtype='i4')
  if not len(d):continue
  x[j:j+len(d)]=batch_np(p,d[:,0],d[:,1]);j+=len(d)
 assert j==4096
 mat=xgb.QuantileDMatrix(DeviceView(torch.from_numpy(x).cuda()),nthread=4,max_bin=NB)
 torch.cuda.empty_cache()
 log('training-only histogram cut sketch',mat.num_row(),'free',free())
 return mat
def matrix(fit,phase,ref=None):
 start=time.time();it=Iter(fit,phase,ref is not None,bsize=1024)
 if ref is None:ref=sketch(fit,phase)
 log('quantize',''.join(p.key for p in fit),phase,it.n,'rows',len(it.parts),'batches','GPU free',free())
 m=xgb.QuantileDMatrix(it,max_bin=NB,nthread=4,max_quantile_batches=3,ref=ref)
 del it;gc.collect();torch.cuda.empty_cache()
 log('matrix',m.num_row(),m.num_col(),'free',free(),'seconds',round(time.time()-start,1))
 assert m.num_col()==6060
 return m
def setup(i,seed):
 return param(i,seed)|dict(device='cuda',nthread=4,max_cached_hist_node=16)
def predict(model,p,phase,ep):
 # Exact inference using only split features. Validate against all 6060 original values.
 model.set_param({'device':'cpu','nthread':4})
 from scipy.sparse import csr_matrix
 net=model[:ep];cols=np.array(sorted(int(s[1:]) for s in net.get_score().keys()),dtype='i4')
 if not len(cols):return output(model,p,phase,ep)
 d,j=xy_index(p,p.step(phase),False);result=[]
 for i in range(0,len(d),4096):
  ds=d[i:i+4096];js=j[i:i+4096]
  r=p.row[ds[:,None]-59+(cols//101),js[:,None]]
  val=np.where(r>=0,p.X[r,cols%101],0.)
  X=csr_matrix((val.ravel(),np.tile(cols,len(ds)),np.arange(len(ds)+1,dtype='i4')*len(cols)),shape=(len(ds),6060))
  z=net.inplace_predict(X)
  if i==0:
   expected=model.inplace_predict(batch_np(p,ds[:512],js[:512]),iteration_range=(0,ep))
   np.testing.assert_allclose(z[:512],expected,rtol=1.e-6,atol=1.e-9)
  result.append(z)
 return np.concatenate(result)
def fit_gpu(src,pools):
 if done(NAME,src):return
 fit=[pools[k] for k in src];targets=[pools[k] for k in DIRS[src]]
 base=LEARN/NAME/('gpu_'+src);base.mkdir(exist_ok=True,parents=True)
 records={p.key:[] for p in targets};t0=time.time()
 if not all((path_of(NAME,src,p.key)/'lock.json').exists() for p in targets):
  train=matrix(fit,'val')
  val=[(matrix([p],'val',train),p.key) for p in targets]
  for i in range(len(GRID)):
   fn=base/(str(i)+'.json');model=base/(str(i)+'.ubj')
   if not fn.exists() or not model.exists():
    hist={}
    net=xgb.train(setup(i,17),train,num_boost_round=1000,evals=val,evals_result=hist,callbacks=[StopMultiple()],verbose_eval=50)
    net.save_model(model);write_json(fn,hist);del net;gc.collect()
   hist=json.loads(fn.read_text())
   for t,r in hist.items():
    curve=np.square(r['rmse']);idx=int(np.argmin(curve))
    records[t].append(dict(index=i,params=setup(i,17),epoch=idx+1,loss=float(curve[idx]),curve=curve.tolist()))
   log(NAME,src,'grid',i,'rounds',len(curve),'best',[(t,h[-1]['epoch']) for t,h in records.items()],'free',free(),'elapsed',round(time.time()-t0,1))
  del val,train;gc.collect()
  for t in targets:
   h=records[t.key];best=min(h,key=lambda x:x['loss'])
   net=xgb.Booster(params={'nthread':4});net.load_model(base/(str(best['index'])+'.ubj'))
   pred=predict(net,t,'val',best['epoch']);save_scores(NAME,src,t,'val',17,pred)
   diff=abs(daily_loss(t,pred)-best['loss'])
   log('validation check at exact feature values',daily_loss(t,pred),'quantized',best['loss'],'difference',diff)
   lock_model(NAME,src,t,h);del net
 picks={}
 for t in targets:
  h=json.loads((path_of(NAME,src,t.key)/'lock.json').read_text())['best']
  picks.setdefault(h['index'],[]).append((t,h['epoch']))
 train=matrix(fit,'year')
 for i,uses in picks.items():
  for seed in SEEDS:
   path=base/('fit_%s_%s.ubj'%(i,seed))
   if not path.exists():
    net=xgb.train(setup(i,seed),train,num_boost_round=max(u for t,u in uses),verbose_eval=False);net.save_model(path)
   else:
    net=xgb.Booster(params={'nthread':4});net.load_model(path)
   for t,n in uses:
    for ph in ('year','ext'):save_scores(NAME,src,t,ph,seed,predict(net,t,ph,n))
   log(NAME,src,'complete',i,seed,'free',free());del net
 for t in targets:complete(NAME,src,t)
 del train;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--src',nargs='+',default=list(DIRS));parser.add_argument('--check',action='store_true')
 args=parser.parse_args();device()
 pools={a:Pool(a) for a in POOLS}
 if args.check:
  m=matrix([pools['A']],'val')
  model=xgb.train(setup(0,17),m,num_boost_round=2,evals=[(m,'train')])
  log('kept',free())
 else:
  for s in args.src:fit_gpu(s,pools)
