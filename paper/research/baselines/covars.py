"""Point-in-time state inputs for HireVAE and PRISM. For day t use exposures t-2 and exits at t."""
from data import *
def make(p):
 with np.load(p.p/'tape.npz') as f:amount=f['amount']
 member=p.t['member'];live=p.t['live']
 turnover=pd.Series(np.nansum(np.where(member&live,amount,0.),axis=1))
 assert (turnover>0).all()
 d=p.t;market=np.zeros(p.n);prior=np.zeros((p.n,101))
 # Prior to the first usable exposure, the observed open return of previous members is still available.
 for i in range(2,p.n):
  k=i-2
  if k<p.fst:
   ix=member[k]&live[k+1]&live[k+2]
   market[i]=(d['intraday'][k+1,ix]*(d['overnight'][k+2,ix]+d['cashadj'][k+2,ix])-1).mean()
   continue
  y=p.y[k,p.ids[k]];ok=np.isfinite(y);z=p.x(k)[ok];y=y[ok];market[i]=y.mean()
  sort=np.argsort(z,axis=0,kind='stable')
  prior[i]=y[sort[-50:]].mean(0)-y[sort[:50]].mean(0)
 r=pd.Series(market)
 m=np.stack([np.column_stack([np.expm1(np.log1p(r).rolling(L,min_periods=1).sum()),
 turnover/turnover.rolling(L,min_periods=1).mean(),r.rolling(L,min_periods=2).std(ddof=0).fillna(0.)]) for L in [5,20,60]],axis=-1)
 assert np.isfinite(m).all() and np.isfinite(prior).all()
 np.savez(CACHE/(p.key+'_state.npz'),market=m.astype('f4'),prior=prior.astype('f4'))
 log('state inputs',p.key,m.shape,np.std(prior[p.start:]))
if __name__=='__main__':
 for key in POOLS:
  p=Pool(key);make(p);del p;gc.collect()
