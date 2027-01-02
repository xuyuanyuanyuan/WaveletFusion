"""Freeze orders using only signal-date values. Opening marks are consumed by execute(), never solve()."""
from pathlib import Path
import warnings
import pandas as pd
import numpy as np
from scipy.optimize import linprog,brentq,OptimizeWarning
from scipy.sparse import coo_matrix,csr_matrix,vstack
warnings.filterwarnings('ignore',message='Unrecognized options detected:.*',category=OptimizeWarning)
def solve(scenario,prob,p,cb,cs,rho=0.,scale=1.,tail=.8,excluded=0.):
 # Exact elimination of q from the paper LP. Variables are buys, sales of existing
 # eligible names, post-cost invested total T, optional VaR and CVaR slacks.
 n=len(p);prob=prob/np.sum(prob);mu=prob@scenario
 assert n>=50 and np.isfinite(scenario).all() and np.isfinite(prob).all() and p.min()>=-1.e-10
 j=np.flatnonzero(p>1.e-12);m=len(j)
 k=len(prob) if rho>0 and len(prob)>1 else 0
 extra=1+k if k else 0
 count=n+m+1+extra
 t=n+m
 b=np.arange(n)
 s=n+np.arange(m)
 cost=np.r_[scale*cb-mu,scale*cs+mu[j],0.]
 if k:cost=np.r_[cost,rho,rho*prob/(1-tail)]
 # Prior positions outside the signal set are targeted for sale. Their fees
 # affect available capital. They are constant in the objective.
 forced=max(0.,float(excluded))
 eq=np.zeros((2,count));eq[0,b]=1;eq[0,s]=-1;eq[0,t]=-1;eq[1,b]=cb;eq[1,s]=cs;eq[1,t]=1
 rhs=np.array([-p.sum(),1-cs*forced])
 cap=np.maximum(.02,p)
 rr=np.r_[b,j,b];cc=np.r_[b,s,np.full(n,t)]
 vv=np.r_[np.ones(n),-np.ones(m),-cap]
 inequality=coo_matrix((vv,(rr,cc)),shape=(n,count)).tocsr()
 bound=-p
 if k:
  risk=np.zeros((k,count))
  risk[:,b]=scale*cb-scenario
  risk[:,s]=scale*cs+scenario[:,j]
  risk[:,t+1]=-1
  risk[:,t+2:]=-np.eye(k)
  inequality=vstack([inequality,csr_matrix(risk)],format='csr')
  bound=np.r_[bound,np.full(k,-scale*cs*forced)]
 ranges=np.zeros((count,2));ranges[:,1]=np.inf;ranges[s,1]=p[j]
 if k:ranges[t+1,0]=-np.inf
 ans=linprog(cost,A_ub=inequality,b_ub=bound,A_eq=eq,b_eq=rhs,bounds=ranges,method='highs',options={'primal_feasibility_tolerance':1.e-8,'dual_feasibility_tolerance':1.e-8,'ipm_optimality_tolerance':1.e-10,'threads':1})
 if not ans.success:raise RuntimeError(str(ans.message))
 q=p+ans.x[b];q[j]-=ans.x[s]
 assert (q>=-2.e-7).all() and np.max(q-cap*q.sum())<2.e-7
 assert abs(q.sum()+cb*ans.x[b].sum()+cs*(forced+ans.x[s].sum())-1)<2.e-7
 return np.maximum(0,q)
def equal(ids,p,cb,cs,excluded):
 base=np.zeros_like(p);base[ids]=1/len(ids)
 def budget(t):
  x=t*base-p
  return t+cb*np.maximum(x,0).sum()+cs*(np.maximum(-x,0).sum()+excluded)-1
 return base*brentq(budget,0.,1.)
def diagonal_mv(mu,p,variance,risk,cb,cs,excl):
 # Maximize q'mu - risk/2 sum(v_i q_i^2) - buy/sell fees, cap and budget.
 riskvar=risk*np.maximum(variance,1.e-5)
 def weight(eta):
  v=mu-eta-riskvar*p
  return np.clip(p+(np.maximum(v-cb,0)+np.minimum(v+cs,0))/riskvar,0,np.maximum(.02,p))
 def budget(eta):
  q=weight(eta);x=q-p
  return q.sum()+cb*np.maximum(x,0).sum()+cs*(np.maximum(-x,0).sum()+excl)-1
 return weight(brentq(budget,float(mu.min()-max(riskvar)-.1),float(mu.max()+.1)))
def target(policy,scenario,prob,p,excluded,cb,cs,rho,scale,var=None):
 mu=prob@scenario
 if np.ptp(mu)<1e-13:return equal(np.arange(len(p)),p,cb,cs,excluded)
 if policy=='top50':
  # Alphabetical order only breaks ties inside nonconstant forecasts.
  top=np.argsort(-mu,kind='stable')[:50]
  return equal(top,p,cb,cs,excluded)
 if policy=='equal':return equal(np.arange(len(p)),p,cb,cs,excluded)
 if policy=='mv':return diagonal_mv(mu,p,var,10.,cb,cs,excluded)
 if policy=='mean':scenario=mu[None];prob=np.ones(1);rho=0.
 return solve(scenario,prob,p,cb,cs,rho,scale,excluded=excluded)
