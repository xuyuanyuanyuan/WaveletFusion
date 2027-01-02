"""Shared training and prediction IO. Evaluation universes depend only on the origin."""
from data import *
import random,io
LEARN=OUT/'learn'
# Optional, only for supplementary refits. Keep validation locks, weights, all account
# paths, attribution outputs and byte-level fingerprints. The main prediction arrays
# and all archived inputs are unaffected by this process-local dictionary.
INMEM=set()
BUFFER={}
def arrayhash(a):
 tmp=io.BytesIO();np.save(tmp,a);return hashlib.sha256(tmp.getbuffer()).hexdigest()
def raw_scores(name,src,t,phase,seed):
 key=(name,src,t,phase,seed)
 if key in BUFFER:return BUFFER[key]
 return np.load(path_of(name,src,t)/(phase+'_'+str(seed)+'.npy'))
def path_of(name,src,tgt):
 return LEARN/name/(src+'_'+tgt)
def split_wide(p,phase,score):
 assert len(score)==sum(len(p.ids[i]) for i in p.step(phase))
 o=np.cumsum([len(p.ids[i]) for i in p.step(phase)])
 return np.split(score,o[:-1])
def save_scores(name,src,p,phase,seed,scores):
 a=np.concatenate(scores) if isinstance(scores,(tuple,list)) else scores
 a=np.asarray(a,dtype='f4').reshape(-1)
 assert np.isfinite(a).all()
 assert len(a)==sum(len(p.ids[i]) for i in p.step(phase)),(name,src,p.key,phase,len(a))
 if name in INMEM:
  BUFFER[(name,src,p.key,phase,seed)]=a.copy()
  return
 base=path_of(name,src,p.key);base.mkdir(exist_ok=True,parents=True)
 file=base/(phase+'_'+str(seed)+'.npy');tmp=file.with_suffix('.tmp.npy')
 np.save(tmp,a);tmp.replace(file)
def load_scores(name,src,p,phase,seed):
 return split_wide(p,phase,raw_scores(name,src,p.key,phase,seed))
def xy_index(p,days,train=True,horizon=1):
 d=np.repeat(days,[len(p.ids[i]) for i in days]);j=np.concatenate([p.ids[i] for i in days])
 if train:
  y=p.y if horizon==1 else p.labels(horizon)
  ok=np.isfinite(y[d,j])
  d=d[ok];j=j[ok]
 return d.astype('i4'),j.astype('i4')
def flat(p,day,ids,lag=60):
 return p.row[day[:,None]+np.arange(1-lag,1,dtype='i4'),ids[:,None]]
def batch_np(p,d,j,lag=60):
 ids=flat(p,d,j,lag);a=p.X[ids];a[ids<0]=0
 return a.reshape(len(d),-1)
def val_arrays(p):
 days=p.step('val');d,j=xy_index(p,days,False)
 y=p.y[d,j].copy();y[d==days[-1]]=np.nan
 return d,j,y
def daily_loss(p,pred):
 d,j,y=val_arrays(p);ok=np.isfinite(y)
 assert pred.shape==d.shape
 return float(np.mean(np.bincount(d[ok],weights=(pred[ok]-y[ok])**2)[days:=np.unique(d[ok])]/np.bincount(d[ok])[days]))
def lock_model(name,src,p,configs):
 s=path_of(name,src,p.key)
 i=min(range(len(configs)),key=lambda k:configs[k]['loss'])
 chosen=configs[i]
 csv([dict(candidate=j,selected=int(j==i),**{k:json.dumps(v,default=str) if isinstance(v,(tuple,list,dict)) else v for k,v in c.items() if k!='curve'}) for j,c in enumerate(configs)],s/'validation.csv')
 write_json(s/'lock.json',dict(method=name,training=src,target=p.key,objective='validation daily MSE',n=len(configs),best=chosen,candidates=configs))
 log(name,src,p.key,'winner',i,'epoch',chosen.get('epoch'),round(chosen['loss'],10))
 return chosen
def done(name,src):
 if name in INMEM:
  return all((name,src,t,ph,i) in BUFFER for t in DIRS[src] for ph in PERIOD for i in ([17] if ph=='val' else SEEDS))
 return all((path_of(name,src,t)/'complete.json').exists() for t in DIRS[src])
def complete(name,src,p,seeds=SEEDS):
 if name in INMEM:
  base=path_of(name,src,p.key)
  h={phase+'_'+str(i)+'.npy':arrayhash(raw_scores(name,src,p.key,phase,i)) for phase in PERIOD for i in ([17] if phase=='val' else seeds)}
  if (base/'complete.json').exists():assert json.loads((base/'complete.json').read_text())==h
  write_json(base/'intermediate.json',dict(model=name,src=src,target=p.key,mode='in memory',arrays=h))
  write_json(base/'complete.json',h)
  return
 files=[path_of(name,src,p.key)/(phase+'_'+str(seed)+'.npy') for phase in PERIOD for seed in ([17] if phase=='val' else seeds)]
 write_json(path_of(name,src,p.key)/'complete.json',{f.name:sha(f) for f in files})
