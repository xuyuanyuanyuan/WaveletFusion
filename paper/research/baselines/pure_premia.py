"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def construct(dt,form,seed):
 p=dt.p
 if form=='random':
  f.torch.manual_seed(seed)
  net=f.Stock(16,64,'path')
  return f.exposures(dt,net.eval(),False,5)
 start=dt.start;D=60 if form=='input60' else 101
 hist=np.zeros((len(p.t['symbol']),D),dtype='f4');last=np.full(len(hist),-8);daily=[];syms=[]
 for i in range(dt.lo,p.n):
  ids=p.ids[i]
  u=np.array(dt.x[p.row[i,ids]] if D==60 else p.x(i),dtype='f4',copy=True)
  live=last[ids]==i-1
  u[live]=(1/3)*u[live]+(1-1/3)*hist[ids[live]]
  hist[ids]=u;last[ids]=i
  u-=u.mean(0);u/=u.std(0).clip(1.e-4)
  if i>=start:daily.append(u);syms.append(ids)
 return NS(p=p,d=D,x=np.concatenate(daily),off=np.cumsum([0]+list(map(len,daily))),symbols=syms,first=start,days=np.arange(start,p.n))

def solve(p,label):
 H=20
 q=np.zeros((len(p.days),p.d));z=np.zeros_like(q);obs=np.zeros(len(q))
 for j,i in enumerate(p.days):
  if i+H+1>=p.p.n:break
  y=label[i,p.symbols[j]].astype('f8')/H
  mask=np.isfinite(y)
  if mask.sum()<max(32,2*p.d):continue
  y=y[mask];y-=y.mean()
  ranks=rankdata(y,method='average');ranks-=ranks.mean();ranks/=ranks.std().clip(1.e-9)
  X=p.x[p.off[j]:p.off[j+1]][mask].astype('f8');X-=X.mean(0)
  G=X.T@X+len(y)*np.eye(p.d)
  q[j]=np.linalg.solve(G,X.T@y)
  z[j]=np.linalg.solve(G,X.T@ranks)
  obs[j]=1.
 return {'return':(q,obs),'rank':(z,obs)}
