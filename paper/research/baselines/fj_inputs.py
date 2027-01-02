"""Rebuild CC17 features from the night tape. No outcome or membership after t is used by a feature at t."""
from data import *
from scipy.linalg import qr
from types import SimpleNamespace as NS
import ast
# Stage I and II are chronologically disjoint. In the new common start the old Jan 2024 split would
# permit under 50 trading days of stock learning. Move the split forward by six months for all arms.
SPLIT='2024-07-01'
def covariates(t):
 # Native eight state features, read AT origin (the archived label arrays were shifted by one).
 def previous(x):return np.concatenate((np.full_like(x[:1],np.nan),x[:-1]))
 def roll(x,n):return pd.DataFrame(x).rolling(n,min_periods=n).mean().to_numpy()
 f=HERE/'native_state.py';s=ast.parse(f.read_text('utf8'))
 functions=[x for x in s.body if isinstance(x,ast.FunctionDef) and x.name=='covariates']
 env=dict(pd=pd,np=np,previous=previous,roll=roll)
 exec(compile(ast.Module(body=functions,type_ignores=[]),str(f),'exec'),env)
 return env['covariates'](t)
def make_x(p):
 with np.load(p.p/'tape.npz') as f:
  pp={k:f[k] for k in ('open','high','low','close','amount','volume')}
 d={**p.t,**pp};cov=covariates(d)
 assert np.isfinite(cov[p.fst:]).all()
 n=d['member'].shape[1];x=np.zeros((len(p.X),60),dtype='f4')
 # 12 contemporaneous cross-sectional features; 5 disjoint history bands as in features.py.
 history=np.zeros((251,n,12),dtype=float);count=np.zeros((251,n),dtype='i4')
 previous=np.zeros((n,6));traded=np.zeros(n,bool);nzero=0
 rawkeys=['open','high','low','close','volume','amount']
 for i in range(p.n):
  ids=np.flatnonzero(d['valid'][i]);obs=np.zeros((n,12))
  if len(ids)>1:
   a=np.column_stack([d[k][i,ids] for k in rawkeys])
   # Missing turnover is filled only by current volume times current close.
   miss=~(a[:,5]>0);nzero+=int(miss.sum());a[miss,5]=a[miss,4]*a[miss,3]
   if not ((a>0)&np.isfinite(a)).all():
    for jj in range(a.shape[1]):
     v=a[:,jj];ok=(v>0)&np.isfinite(v)
     if not ok.all():v[~ok]=np.median(v[ok]) if ok.any() else 1.
   v=np.log(a);op,hi,lo,cl,vol,amt=v.T;prev=previous[ids];seen=traded[ids]
   r=np.where(seen,cl-prev[:,3],cl-op);dv=np.where(seen,vol-prev[:,4],0);da=np.where(seen,amt-prev[:,5],0)
   mr=r.mean()
   z=np.column_stack((np.where(seen,op-prev[:,3],0),cl-op,hi-np.maximum(op,cl),np.minimum(op,cl)-lo,dv,da,r,abs(r),vol,amt,(r-mr)*mr,r*dv))
   obs[ids]=zscore(np.clip(z,*np.quantile(z,[.01,.99],axis=0)),axis=0)
   previous[ids]=v
  traded=d['valid'][i]
  curr=(i+1)%251;history[curr]=history[i%251]+obs;count[curr]=count[i%251]+traded
  if i<p.fst:continue
  assert np.array_equal(p.ids[i],ids)
  for l,(a,b) in enumerate([(0,1),(1,5),(5,20),(20,60),(60,250)]):
   h=(i+1-a)%251;j=(i+1-b)%251
   z=(history[h,ids]-history[j,ids])/np.sqrt(np.maximum(1,count[h,ids]-count[j,ids]))[:,None]
   x[p.row[i,ids],12*l:12*l+12]=np.clip(zscore(z,axis=0,eps=.12),-5,5)
 assert np.isfinite(x).all()
 return x,cov,nzero
def prep(p,projection=True):
 x,cov,miss=make_x(p);start=int(p.d.searchsorted(SPLIT));tail=int(p.d.searchsorted('2024-06-28',side='right'))
 sample=[];ends=[]
 labs=[p.y,p.labels(5),p.labels(20)]
 for i in range(p.start,tail-21):
  ids=p.ids[i];v0=p.row[i,ids]
  y=np.column_stack([z[i,ids] for z in labs])
  fut=p.row[i+np.arange(1,6),:][:,ids].T
  ok=np.isfinite(y).all(1)&(fut>=0).all(1)
  if ok.sum()>=64:sample.append((v0[ok],fut[ok],y[ok],ids[ok]));ends.append(p.d[i+21])
 assert len(sample)>100 and max(ends)<SPLIT
 del labs
 qs=[];lo=start-20
 if projection:
  for i in range(lo,p.n):
   a=p.x(i);a-=a.mean(0)
   q,r,j=qr(a,mode='economic',pivoting=True,check_finite=False)
   rank=int(np.sum(abs(np.diag(r))>abs(r[0,0])*1e-7))
   qs.append(np.asarray(q[:,:rank],dtype='f4',order='C'))
 log('FJ inputs',p.key,'fit days',len(sample),'cut',max(ends),'n',len(x),'amount imputed',miss)
 return NS(p=p,x=x,cov=cov,sample=sample,qs=qs,start=start,lo=lo,stock_last=max(ends),miss=miss)
def basis_fit(data,src,phase,reg=2.,h=1,from_stage2=True):
 # Pooled constant factor premium as in base_coef. Per-day equal weighting.
 G=np.zeros((101,101));c=np.zeros(101);num=0;last=[]
 for key in src:
  one=data[key];p=one.p;lab=p.y if h==1 else p.labels(h)
  for i in p.train(phase,h):
   if from_stage2 and i<one.start:continue
   y=lab[i,p.ids[i]].astype(float);ok=np.isfinite(y);y=y[ok];a=p.x(i)[ok]
   a-=a.mean(0);y-=y.mean()
   G+=a.T@a/len(a);c+=a.T@y/(len(a)*h);num+=1
   last.append(p.d[i+1+h])
 assert max(last)<=CUT[phase]
 return np.linalg.solve(G+reg*num*np.eye(101),c),dict(n=num,cut=max(last),h=h,reg=reg)
if __name__=='__main__':
 for k in POOLS:
  a=prep(Pool(k),False)
  print(k,a.x.shape,round(float(a.x.std()),4),flush=True);del a;gc.collect()
