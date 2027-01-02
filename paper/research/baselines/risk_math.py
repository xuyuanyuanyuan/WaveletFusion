import numpy as np, pandas as pd
from scipy.optimize import brentq

def fund(w,p,excluded,cb,cs):
 """Scale projected target to finance actual charges by a contraction in total invested capital."""
 T=1.
 for _ in range(6):
  dif=T*w-p
  T=1.-cb*np.maximum(dif,0.).sum()-cs*(np.maximum(-dif,0.).sum()+excluded)
 q=T*w
 d=q-p
 assert abs(q.sum()+cb*np.maximum(d,0.).sum()+cs*(np.maximum(-d,0.).sum()+excluded)-1.)<5.e-10
 return q

def project(x,p,cap,d,cb,cs):
 # Solve the budget multiplier conditional on the few risk multipliers.
 # Component solution is a capped asymmetric soft threshold around the old book.
 left=x-cb;right=x+cs
 def w_at(z):
  return np.minimum(np.maximum(p+(np.maximum(left-z,0.)+np.minimum(right-z,0.))/d,0.),cap)
 lo=float((left-d*(cap-p)).min()-.00001)
 hi=float((right+d*p).max()+.00001)
 nu=brentq(lambda q:w_at(q).sum()-1.,lo,hi,xtol=2.e-17,rtol=2.e-15)
 w=w_at(nu)
 active=(w>1.e-13)&(w<cap-1.e-13)&((left>nu)|(right<nu))
 return w,active,nu

def quadratic(mu,p,F,cb,cs,curvature,smoothing,trade_risk=False):
 """Strongly convex QP via partial duality and a reduced semismooth Newton system.
 Objective minimized is .5*k*||w||^2 + .5*eta*||w-p||^2 + .5*||F'(w-o)||^2
 + cb*sum((w-p)+) + cs*sum((p-w)+) - mu'w. Here o=p for state and 0 otherwise.
 Returns budget and factor-consistency residual. Independent OSQP check in audit.py.
 """
 k=curvature;d=k+smoothing
 x=mu-k*p
 cap=np.maximum(.02,p)
 if F is None:
  w,_,_=project(x,p,cap,d,cb,cs)
  return w,abs(w.sum()-1.)
 D=F.shape[1];I=np.eye(D)
 offset=F.T@p if trade_risk else np.zeros(D)
 def probe(z):
  y=x-F@z
  w,act,nu=project(y,p,cap,d,cb,cs)
  dw=w-p
  val=(y+d*p)@w-.5*d*(w@w)-cb*np.maximum(dw,0.).sum()-cs*np.maximum(-dw,0.).sum()+offset@z+.5*(z@z)
  return val,F.T@w-offset-z,w,act
 z=np.zeros(D);val,res,w,act=probe(z)
 for _ in range(70):
  err=max(abs(w.sum()-1.),abs(res).max())
  if err<2.e-11:return w,err
  rows=F[act]
  if len(rows)>1:
   centered=rows-rows.mean(0)
   dz=np.linalg.solve(I+centered.T@centered/d,res)
  else:dz=res
  decrease=res@dz
  step=1.
  for _ in range(36):
   zn=z+step*dz
   trial=probe(zn)
   if trial[0]<=val-1.e-4*step*decrease+2.e-17:break
   step*=.5
  z=zn;val,res,w,act=trial
 raise ArithmeticError(('QP did not converge',err,len(p),k,d,D))

def build_risk(v):
 t=v.t;b=pd.Series(t['benchmark_tr'],dtype='float64')
 k=b.pct_change();r=t['ret'];valid=t['valid']
 count=valid.sum(axis=1).clip(1)
 x=np.where(valid,r,0.)
 av=x.sum(1)/count;av=pd.Series(av).mask(count<50)
 samp=pd.Series(np.sqrt((x*x).sum(1)/count)).mask(count<50)
 disp=pd.Series(np.sqrt(np.maximum(0.,samp**2-av**2)))
 weak=pd.Series(((x<0)&valid).sum(1)/count).mask(count<50)
 cap=pd.Series(((abs(x)>.04)&valid).sum(1)/count).mask(count<50)
 gap=pd.Series(np.sqrt((np.where(valid,t['overnight']-1,0.)**2).sum(1)/count)).mask(count<50)
 return {'p':b,'index':k,'equal':av,'disp':disp,'rms':samp,'down':k.clip(upper=0),'downEq':av.clip(upper=0),'gap':gap,'weak':weak,'large':cap}

def series(kind,a,L,F=1):
 p=a['p'];last=p if F==1 else p.rolling(F).mean()
 if kind=='dd':return 1.-last/p.rolling(L).max()
 if kind=='ma':return 1.-last/p.rolling(L).mean()
 if kind=='perf':return 1.-last/last.shift(L)
 if kind=='ema':return 1.-last/p.ewm(span=L,adjust=False).mean()
 if kind in ('index','equal','disp','rms','down','downEq','gap'):
  return np.sqrt(252.*a[kind].pow(2).rolling(L).mean())
 if kind in ('weak','large'):return a[kind].rolling(L).mean()
 if kind.startswith('relative_'):
  k=kind.split('_')[1]
  return series(k,a,F)/series(k,a,L).clip(lower=1e-6)
 if kind.startswith('corr_'):
  return a['index'].rolling(L).corr(a[kind.split('_')[1]])
 raise ValueError(kind)

def risktarget(a,c):
 y=series(c['risk'],a,int(c['span']),int(c.get('fast',1)))
 z=((y-c['lo'])/(c['hi']-c['lo'])).clip(0.,1.)
 if c.get('memory',1)>1:z=z.ewm(span=c['memory'],adjust=False).mean()
 return y.values,z.values
