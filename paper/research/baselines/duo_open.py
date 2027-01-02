"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def normalized(z):
 z=np.asarray(z,dtype=float);x=z-z.mean()
 return x*(.0001/max(x.std(),1.e-14)) if np.ptp(z)>1.e-13 else np.zeros_like(x)

def checksum(z):return hashlib.sha256(np.concatenate(z).astype('<f8').tobytes()).hexdigest()

def runbook(p,obs,z,params,fast=False):
 size,curv,var=params
 account=Account(p,bps=15.,lots=True)
 if fast:r=[];turn=[]
 else:raw=[]
 assert len(obs)==len(z)
 gap=0.
 for a,score in zip(obs,z):
  F=a.expo[var]
  delta,err,b=execute(account,a,size*score,F,curv,.003,1.)
  day=account.execute(a.i,delta)
  gap=max(gap,err)
  if fast:r.append(day['net']);turn.append(day['turnover'])
  else:
   day.update(exposure=b,target_beta=a.level,commission=(day['cost']-day['tax'])*2/3,slip=(day['cost']-day['tax'])/3,
     delisted_order=(p.t['withdrawn'][a.i+1]&(delta>0)).sum())
   raw.append(day)
 if fast:return np.asarray(r),np.asarray(turn),gap
 df=pd.DataFrame(raw)
 assert df.err.max()<1.e-9 and df.cash.min()>=-1.e-9
 assert np.max(abs((df.net+1.).cumprod()-df.after/account.start))<1e-9
 assert np.max(abs(df.cost-(df.turnover*.0015+df.sell*account.tax)*(1.+df.carry)))<1.e-10
 return df,gap
