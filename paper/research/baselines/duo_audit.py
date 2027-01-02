"""Single-universe portfolio execution and risk controls."""
from data import *
from allocate import Account,ar,sr,mdd,stats
from types import SimpleNamespace as NS
from scipy.optimize import brentq
import ast,copy
AUX=BASE/'alloc'; DUO=BASE/'duo'; READ=OUT/'readout'; HEREOLD=DUO/'results/chosen'
FROZ=AUX/'inputs'; CACHE_D=OUT/'duo'
from risk_math import fund, project, quadratic, build_risk, series, risktarget
def risk_load(x,lv,gamma,variance):
 y=(x.beta[:,None]-lv)*np.sqrt(gamma)
 return np.column_stack((y,x.Z*np.sqrt(variance))) if variance>0. else y
def execute(a,obs,mu,F,curvature,smoothing,scale,cb=None,cs=None):
 nav=a.cash+a.h.sum();old=a.h/nav;u=old[obs.ids]
 cb=a.cb if cb is None else cb;cs=a.cs if cs is None else cs
 w,err=quadratic(mu,u,F,cb*scale,cs*scale,curvature,smoothing)
 assert abs(w.sum()-1.)<1e-10 and w.min()>-1.e-10 and np.max(w-np.maximum(.02,u))<1.e-10 and err<1.e-9
 q=fund(w,u,max(0.,old.sum()-u.sum()),a.cb,a.cs)
 move=-old;move[obs.ids]+=q;move[abs(move)<1.e-10]=0.
 return move*nav,err,w@obs.beta
