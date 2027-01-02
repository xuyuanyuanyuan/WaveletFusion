"""CPU histogram trees on the full 60 x 101 lag stack. Batch quantization for low RAM."""
from learnbase import *
import xgboost as xgb
import psutil, argparse
NT=int(os.environ.get('TREE_NT','6'));NB=int(os.environ.get('TREE_BINS','128'))
NAME='XGBoost'
GRID=[(4,.05,1.,1.,1.,1.),(2,.03,.8,.2,10.,5.),(3,.08,.8,.3,20.,3.),
      (5,.03,.75,.15,30.,10.),(6,.05,.9,.25,10.,5.),(3,.02,1.,.5,5.,1.),
      (2,.1,.85,.5,15.,10.),(4,.02,.8,.1,50.,5.),(5,.08,.9,.4,5.,1.),(3,.05,.7,.2,50.,15.)]
class Lagged(xgb.DataIter):
 def __init__(self,pools,phase,validation=False):
  super().__init__();self.steps=[];self.position=0;self.len=0;self.order=[]
  for p in pools:
   a=p.step('val')[:-1] if validation else p.train(phase)
   d,j=xy_index(p,a);weights=1./np.bincount(d)[d]
   self.len+=len(d);self.order.extend([p.key]*len(a))
   for f in range(0,len(d),4096):
    self.steps.append((p,d[f:f+4096],j[f:f+4096],weights[f:f+4096]))
  self.norm=self.len/len(self.order)
 def reset(self):self.position=0
 def next(self,input_data):
  if self.position>=len(self.steps):return False
  p,d,j,w=self.steps[self.position]
  input_data(data=batch_np(p,d,j),label=p.y[d,j],weight=(w*self.norm).astype('f4'))
  self.position+=1;return True
def qmat(pools,phase,ref=None):
 it=Lagged(pools,phase,ref is not None)
 log('XGB',''.join(p.key for p in pools),phase,'val' if ref else 'fit','rows',it.len,'memory GB',round(psutil.virtual_memory().available/1e9,2))
 return xgb.QuantileDMatrix(it,ref=ref,nthread=NT,max_bin=NB)
def param(i,seed):
 depth,lr,sample,col,child,l2=GRID[i]
 return dict(objective='reg:squarederror',eval_metric='rmse',seed=seed,tree_method='hist',device='cpu',nthread=NT,max_bin=NB,max_depth=depth,eta=lr,subsample=sample,colsample_bytree=col,min_child_weight=child,reg_lambda=l2)
def output(net,p,phase,num):
 d,j=xy_index(p,p.step(phase),False);pred=[]
 for i in range(0,len(d),3072):
  x=batch_np(p,d[i:i+3072],j[i:i+3072]);pred.append(net.inplace_predict(x,iteration_range=(0,num)))
 return np.concatenate(pred)
class StopMultiple(xgb.callback.TrainingCallback):
 def __init__(self,patience=50):self.patience=patience
 def after_iteration(self,model,epoch,evals_log):
  return all(epoch-np.argmin(g['rmse'])>=self.patience for g in evals_log.values())
def run(src,pools):
 if done(NAME,src):return
 fit=[pools[k] for k in src];targets=[pools[k] for k in DIRS[src]]
 base=LEARN/NAME/('history_'+src);base.mkdir(exist_ok=True,parents=True)
 records={p.key:[] for p in targets}
 if not all((path_of(NAME,src,p.key)/'lock.json').exists() for p in targets):
  train=qmat(fit,'val')
  val=[(qmat([p],'val',train),p.key) for p in targets]
  for i in range(len(GRID)):
   fn=base/(str(i)+'.json');model=base/(str(i)+'.ubj')
   if not fn.exists() or not model.exists():
    par=param(i,17);hist={}
    net=xgb.train(par,train,num_boost_round=1000,evals=val,evals_result=hist,callbacks=[StopMultiple()],verbose_eval=False)
    net.save_model(model);write_json(fn,hist);del net
   hist=json.loads(fn.read_text())
   for t,r in hist.items():
    curve=np.square(r['rmse']);idx=int(np.argmin(curve))
    records[t].append(dict(index=i,params=param(i,17),epoch=idx+1,loss=float(curve[idx]),curve=curve.tolist()))
   log(NAME,src,'grid',i,'rounds',len(curve),'best',[(t,h[-1]['epoch']) for t,h in records.items()])
  del val,train;gc.collect()
  for t in targets:
   h=records[t.key];best=min(h,key=lambda x:x['loss'])
   net=xgb.Booster(params={'nthread':NT});net.load_model(base/(str(best['index'])+'.ubj'))
   pred=output(net,t,'val',best['epoch']);save_scores(NAME,src,t,'val',17,pred)
   log('validation check exact float predictions',daily_loss(t,pred),'quantized',best['loss'])
   lock_model(NAME,src,t,h);del net
 picks={}
 for t in targets:
  h=json.loads((path_of(NAME,src,t.key)/'lock.json').read_text())['best']
  picks.setdefault(h['index'],[]).append((t,h['epoch']))
 train=qmat(fit,'year')
 for i,uses in picks.items():
  for seed in SEEDS:
   path=base/('fit_%s_%s.ubj'%(i,seed))
   if not path.exists():
    net=xgb.train(param(i,seed),train,num_boost_round=max(u for t,u in uses),verbose_eval=False);net.save_model(path)
   else:
    net=xgb.Booster(params={'nthread':NT});net.load_model(path)
   for t,n in uses:
    for ph in ('year','ext'):save_scores(NAME,src,t,ph,seed,output(net,t,ph,n))
   log(NAME,src,'complete',i,seed);del net
 for t in targets:complete(NAME,src,t)
 del train;gc.collect()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--src',nargs='+',default=list(DIRS));args=parser.parse_args()
 pools={a:Pool(a) for a in POOLS}
 for src in args.src:run(src,pools)
