"""Order decision, continuous opening book, and reporting. No use of tomorrow's availability in decisions."""
from data import *
from engine import Account
from orders import solve,equal
import itertools
STAT=OUT/'classical'
BOOK=OUT/'accounts'
# Per-date cross-sectional calibration in basis points. A common grid for all forecasters.
SCALES=(2.,4.,6.,8.,10.,12.,16.,20.,25.,32.,50.,80.)
def adjust(q,cb,cs,p,ex):
 return float(q.sum()+cb*np.maximum(q-p,0).sum()+cs*(np.maximum(p-q,0).sum()+ex))
def quick(mu,p,cb,cs,ex,scale=1):
 """KKT solution to the WMS common LP with a post-cost cap and turnover kink.
 If dual consistency is unavailable, dispatch to the archived exact solver.
 """
 if np.ptp(mu)<1e-13:return equal(np.arange(len(p)),p,cb,cs,ex)
 n=len(p);cap=np.maximum(.02,p);j=np.flatnonzero(p>1.e-13);m=len(j)
 eta=0.;u=1.;keys=None
 for _ in range(12):
  D=scale+eta
  if D<=0:break
  # Buy and keep margins differ by the full round trip friction, including sales tax.
  margin=np.concatenate([mu[j]+D*cs,mu-D*cb])
  if keys is None or np.any(np.diff(margin[keys])>0):keys=np.argsort(-margin,kind='stable')
  ceil=u*cap; kept=np.minimum(p,ceil)
  qty=np.concatenate([kept[j],ceil-kept])[keys]
  cumulative=np.cumsum(qty);a=min(np.searchsorted(cumulative,u),len(keys)-1);sel=keys[:a+1]
  if cumulative[a]<u-1e-9:break
  v=qty[:a+1].copy();v[-1]+=u-cumulative[a]
  q=np.zeros(n);mask=sel<m;q[j[sel[mask]]]=v[mask];q[sel[~mask]-m]+=v[~mask]
  cost=cb*np.maximum(q-p,0).sum()+cs*(np.maximum(p-q,0).sum()+ex)
  gamma=margin[keys[a]]
  end=np.where(ceil<=p,mu+D*cs,mu-D*cb)
  dual=float(gamma+np.maximum(end-gamma,0)@cap)
  if abs(1-cost-u)<2e-11 and abs(dual-eta)<1.e-9:
   assert np.min(q)>-1e-10 and np.max(q-q.sum()*cap)<1e-9
   return np.maximum(q,0.)
  u=1-cost;eta=dual
 return solve(mu[None],np.ones(1),p,cb,cs,scale=scale,excluded=ex)
def mv(mu,p,cb,cs,ex,r,risk,penalty):
 # The night's 50/50 historical covariance and diagonal shrinkage QP.
 import clarabel as cl
 from scipy import sparse as sp
 n=len(mu);j=np.flatnonzero(p>1e-12);m=len(j);h=len(r);cap=np.maximum(.02,p)
 raw=(r-r.mean(0))/np.sqrt(2*(h-1));diag=(raw*raw).sum(0)+1.e-9
 I=sp.eye(n,format='csc');J=sp.eye(m,format='csc')
 one=np.ones((1,n));sold=np.ones((1,m))
 total=2*n+m+1+h
 E=sp.bmat([[I,-I,I[:,j],None,None],[sp.csc_matrix(one),None,None,sp.csc_matrix([[-1.]]),None],
 [None,sp.csc_matrix(cb*one),sp.csc_matrix(cs*sold),sp.eye(1),None],[sp.csc_matrix(raw),None,None,None,-sp.eye(h)]],format='csc')
 rhs=np.r_[p,0.,1-cs*ex,np.zeros(h)]
 nonneg=-sp.eye(2*n+m,total,format='csc')
 limit=sp.eye(m,total,k=2*n,format='csc')
 caps=sp.hstack([I,sp.csc_matrix((n,n+m)),sp.csc_matrix(-cap[:,None]),sp.csc_matrix((n,h))])
 A=sp.vstack([E,nonneg,limit,caps],format='csc')
 B=np.r_[rhs,np.zeros(2*n+m),p[j],np.zeros(n)]
 cones=[cl.ZeroConeT(len(rhs)),cl.NonnegativeConeT(len(B)-len(rhs))]
 c=1000*np.r_[-mu,np.full(n,cb+penalty),np.full(m,cs+penalty),0.,np.zeros(h)]
 P=sp.diags(1000*risk*np.r_[diag,np.zeros(n+m+1),np.ones(h)],format='csc')
 cfg=cl.DefaultSettings();cfg.verbose=False;cfg.max_threads=1
 cfg.tol_gap_abs=cfg.tol_gap_rel=cfg.tol_feas=1e-9
 ans=cl.DefaultSolver(P,c,A,B,cones,cfg).solve()
 if str(ans.status) not in ('Solved','AlmostSolved'):raise ArithmeticError(str(ans.status))
 q=np.maximum(0.,np.asarray(ans.x[:n]));q[q<1e-11]=0.
 assert abs(adjust(q,cb,cs,p,ex)-1)<1.e-6 and (q-cap*q.sum()).max()<1.e-6
 return q
def plan(acc,pool,i,z,mode,config):
 ids=pool.ids[i];before=acc.h.sum()+acc.cash;old=acc.h/before
 p=old[ids];ex=max(0.,old.sum()-p.sum());cb=acc.cb;cs=acc.cs
 if callable(mode):q=mode(pool,i,z,config,p,cb,cs,ex)
 elif mode=='equal':q=equal(np.arange(len(ids)),p,cb,cs,ex)
 elif mode=='mv':
  l,r,penalty=config
  q=mv(z,p,cb,cs,ex,pool.t['ret'][i+1-l:i+1,ids],r,penalty)
 elif mode=='plain50':q=equal(np.argsort(-z,kind='stable')[:50],p,cb,cs,ex)
 else:
  mu=zscore(z)*config*.0001
  q=quick(mu,p,cb,cs,ex)
 move=-old;move[ids]+=q;move[np.abs(move)<1.e-9]=0.
 return move*before
def evaluate(p,phase,scores,config=10,mode='lp',bps=15,audit=False,track=False):
 seq=p.step(phase);acc=Account(p,bps=bps,lots=True,audit=audit)
 records=[];hold=[]
 if scores is not None:
  assert len(scores)==len(seq)
 for j,i in enumerate(seq):
  z=scores[j].astype(float) if scores is not None else None
  if z is not None:assert len(z)==len(p.ids[i]) and np.isfinite(z).all()
  order=plan(acc,p,i,z,mode,config)
  entry=p.t['withdrawn'][i+1]&(order>0.)
  row=acc.execute(i,order)
  row['delisted_order']=int(np.sum(entry));row['blocked_upper']-=int(np.sum(entry))
  row['commission']=(row['cost']-row['tax'])*10./bps if bps>0 else 0.
  row['slip']=row['cost']-row['tax']-row['commission']
  if track:hold.append(acc.h.copy()/row['after'])
  records.append(row)
 df=pd.DataFrame(records)
 assert df.err.max()<1.e-10 and df.cash.min()>-1.e-8
 assert np.max(np.abs(np.cumprod(1.+df.net)-df.after/acc.start))<1.e-9
 assert (df.origin<df.date).all() and np.max(np.abs(df.cost-(df.turnover*bps*1e-4+df.sell*acc.tax)*(1+df.carry)))<1e-10
 if track:return df,acc,np.stack(hold)
 return df
def ar(r):
 return np.expm1(np.log1p(np.asarray(r,dtype=float)).mean()*252)*100
def sr(r):
 r=np.asarray(r,dtype=float)
 return np.sqrt(252)*r.mean()/max(r.std(ddof=1),1e-12)
def mdd(r):
 nav=np.r_[1.,np.cumprod(1+np.asarray(r))]
 return float(np.max(1.-nav/np.maximum.accumulate(nav))*100.)
def stats(df):
 r=df.net.to_numpy();b=df.benchmark_tr.to_numpy()
 beta=np.cov(r,b)[0,1]/np.var(b,ddof=1)
 return dict(days=len(df),ar=ar(r),sharpe=sr(r),mdd=mdd(r),total=100*(np.prod(1.+r)-1),gross_ar=ar(df.gross),
  to=100*df.turnover.mean(),one_way=50*df.turnover.mean(),cost_bp=1e4*df.cost.mean(),fees_bp=1e4*df.commission.mean(),slip_bp=1e4*df.slip.mean(),tax_bp=1e4*df.tax.mean(),
  idx_ar=ar(b),excess=ar(r)-ar(b),ir=sr(r-b) if np.std(r-b)>1e-12 else np.nan,beta=beta,alpha=25200*(r.mean()-beta*b.mean()),cash_pct=df.cash.mean()*100,
  held=df.held.mean(),halts=df.halt_orders.sum(),upper=df.blocked_upper.sum(),lower=df.blocked_lower.sum(),removed=df.delisted_order.sum(),err=df.err.max())
def prediction_stats(p,phase,scores):
 dates=p.step(phase);IC=[];RI=[];sp=[];ms=[];oo=[]
 # Long/short spreads are a score diagnostic, never added to account returns.
 for i,z in zip(dates[:-1],scores[:-1]):
  y=p.y[i,p.ids[i]].astype(float);ok=np.isfinite(y);y=y[ok];x=z[ok].astype(float)
  if x.std()<1.e-15:continue
  IC.append(corr(x,y));RI.append(corr(rank(x),rank(y)));ms.append(((x-y)**2).mean());oo.append((y*y).mean())
  j=np.argsort(x);a=len(x)//5;sp.append(1.e4*(y[j[-a:]].mean()-y[j[:a]].mean()))
 if not IC:return {}
 return dict(ic=np.mean(IC),rankic=np.mean(RI),icir=np.mean(IC)/max(float(np.std(IC,ddof=1)),1.e-10),ic_days=len(IC),ls_bp=np.mean(sp),mse=np.mean(ms),mse_zero=np.mean(oo))
def account_path(name,src,p):return BOOK/name/(src+'_'+p.key)
def select(name,src,p,scores,mode='lp',grid=None):
 path=account_path(name,src,p);lock=path/'allocation.json'
 if lock.exists():return json.loads(lock.read_text())['best']
 if grid is None:grid=SCALES
 out=[]
 for j,c in enumerate(grid):
  trial=path/'grid'/('%03d.json'%j)
  if mode=='mv' and trial.exists():
   row=json.loads(trial.read_text());assert list(row['config'])==list(c)
  else:
   df=evaluate(p,'val',scores,c,mode);row=dict(config=c,**stats(df))
   if mode=='mv':write_json(trial,row)
  out.append(row)
 idx=max(range(len(out)),key=lambda i:(out[i]['sharpe'],-out[i]['to']))
 csv([dict(**v,selected=int(i==idx)) for i,v in enumerate(out)],path/'allocation.csv')
 write_json(lock,dict(best=out[idx]['config'],mode=mode,n=len(out),criterion='max validation net Sharpe, then less turnover',validation=out[idx]))
 return out[idx]['config']
def record(name,src,p,phase,seed,scores,config,mode='lp',write=True):
 folder=account_path(name,src,p);base=folder/(phase+'_'+str(seed))
 dest=base.with_suffix('.json')
 if dest.exists() and write:return json.loads(dest.read_text())
 df,acc,hold=evaluate(p,phase,scores,config,mode,track=True)
 pred=prediction_stats(p,phase,scores) if scores is not None else {}
 result=dict(model=name,src=src,pool=p.key,direction=src+'_'+p.key,phase=phase,seed=seed,config=config,**stats(df),**pred)
 if write:
  if name.startswith('FJ-') and name not in ('FJ-CC17','FJ-noJEPA','FJ-MVTO'):
   from ledger_io import new_compressed_ledger
   new_compressed_ledger(df,base)
  else:csv(df,base.with_suffix('.csv'))
  if acc.events:csv(acc.events,folder/(phase+'_'+str(seed)+'_events.csv'))
  pos=np.argwhere(hold>0);w=hold[hold>0]
  np.savez_compressed(base.with_suffix('.npz'),row=pos[:,0].astype('i2'),col=pos[:,1].astype('i2'),weight=w.astype('f4'))
  write_json(dest,result)
 return result
def market(p):
 for phase in PERIOD:
  name='EqualWeight';base=account_path(name,p.key,p)
  rec=record(name,p.key,p,phase,0,None,1,'equal')
  df=pd.read_csv(base/(phase+'_0.csv'))
  for key,label in [('benchmark','IndexPrice'),('benchmark_tr','MarketBeta')]:
   g=df.copy();g['net']=g['gross']=g[key];g['after']=np.cumprod(1.+g.net);g['before']=g.after.shift(1,fill_value=1.)
   for c in ['buy','sell','turnover','one_way','cost','tax','commission','slip','err','blocked_upper','blocked_lower','halt_orders','delisted_order','cash','held']:g[c]=0.
   g=g[['origin','date','before','after','net','gross','benchmark','benchmark_tr','turnover','one_way','tax','cost','commission','slip','buy','sell','held','cash','err','blocked_upper','blocked_lower','halt_orders','delisted_order']]
   folder=account_path(label,p.key,p);csv(g,folder/(phase+'_0.csv'))
   write_json(folder/(phase+'_0.json'),dict(model=label,src=p.key,pool=p.key,direction=p.key+'_'+p.key,phase=phase,seed=0,config=None,**stats(g)))
  if phase=='year':log('market',p.key,'TR AR',round(ar(df.benchmark_tr),2),'EW',round(rec['ar'],2))
MAP=dict(ridge='RollingRidge',ic='ICweighted',ms='MarkovSwitching',mr='MarkovRidge',mv='RidgeMVTO',static='RidgeSource',adapt='RidgeAdapt')
def classical(src,p,key):
 path=STAT/(src+'_'+p.key)/('ridge' if key=='mv' else key)
 name=MAP[key]
 if (account_path(name,src,p)/'ext_0.json').exists():return
 if not (path/'lock.json').exists():log('waiting',path.name,src,p.key);return
 mode='mv' if key=='mv' else 'lp'
 with np.load(path/'coef.npz') as z:
  for ph in PERIOD:
   s=[v[0]+p.x(i)@v[1:] for i,v in zip(p.step(ph),z[ph])]
   if ph=='val':
    grid=list(itertools.product([20,60],[1.,5.,20.,80.,200.],[.0001,.0005,.001,.002,.004])) if mode=='mv' else SCALES
    c=select(name,src,p,s,mode,grid)
   r=record(name,src,p,ph,0,s,c,mode)
   if ph=='year':log(name,src,p.key,'AR SR',round(r['ar'],2),round(r['sharpe'],3),c)
def runlearn(name,src,p):
 from learnbase import load_scores,path_of
 path=path_of(name,src,p.key)
 if not (path/'complete.json').exists():return
 if (account_path(name,src,p)/'ext_43.json').exists():return
 s=load_scores(name,src,p,'val',17)
 c=select(name,src,p,s)
 record(name,src,p,'val',17,s,c)
 for ph in ('year','ext'):
  vals=[]
  for seed in SEEDS:
   s=load_scores(name,src,p,ph,seed)
   r=record(name,src,p,ph,seed,s,c)
   vals.append([r['ar'],r['sharpe'],r['mdd']])
  if ph=='year':log(name,src,p.key,'AR SR DD',np.mean(vals,axis=0).round(3).tolist(),c)
def test():
 rr=np.random.default_rng(29)
 gaps=[]
 for rep in range(48):
  n=rr.integers(60,510);p=np.zeros(n);p[:55]=rr.uniform(.01,.025,55)
  p*=rr.uniform(.8,1.)/p.sum();e=rr.random()*(1-p.sum());cb=.0015;cs=cb+.0005*(rep%2)
  mu=rr.standard_normal(n)*(SCALES[rep%len(SCALES)]*.0001)
  a=quick(mu,p,cb,cs,e)
  b=solve(mu[None],np.ones(1),p,cb,cs,excluded=e)
  def obj(x):return x@mu-cb*np.maximum(x-p,0).sum()-cs*np.maximum(p-x,0).sum()
  gaps.append(abs(obj(a)-obj(b)))
  assert abs(adjust(a,cb,cs,p,e)-1)<1.e-8
 assert max(gaps)<1.e-8,max(gaps)
 log('Max LP discrepancy',max(gaps))
 write_json(OUT/'kkt.json',dict(maxgap=max(gaps),cases=len(gaps)))
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('task',choices=['basic','mv','learn','test']);a.add_argument('--src',nargs='+',default=list(DIRS));a.add_argument('--model',nargs='+',default=[]);a.add_argument('--tgt',nargs='+',default=list(POOLS))
 b=a.parse_args()
 if b.task=='test':test();sys.exit(0)
 for t in b.tgt:
  p=Pool(t)
  if b.task=='basic':market(p)
  for s in b.src:
   if t not in DIRS[s]:continue
   if b.task=='learn':
    for m in b.model:runlearn(m,s,p)
   else:
    for k in (('mv',) if b.task=='mv' else ('ridge','ic','ms','mr')):classical(s,p,k)
  del p;gc.collect()
