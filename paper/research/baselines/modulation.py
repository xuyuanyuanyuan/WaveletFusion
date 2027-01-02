"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def us(x):
 z=x-x.mean(0)
 return z/z.std(0).clip(1.e-10)

def estimate(b,o,w):
 c=w/w.sum(1,keepdims=True)
 wt=c*o[:,None]
 den=f.delayed(wt,60,21).clip(1.e-14)
 num=f.delayed(wt[:,:,None]*b[:,None,:],60,21)
 return np.einsum('tk,tkd->td',c,num/den[:,:,None])

def relative(X,S,interact):
 Z=us(X.astype(float))
 if interact:Z=np.column_stack([Z,Z*us(S.sum(1))[:,None]])
 # Remove only the already tradable stock scores, including a constant.
 base=np.column_stack([np.ones(len(S)),S])
 Z-=base@np.linalg.lstsq(base,Z,rcond=1.e-10)[0]
 Z=us(Z)
 return Z

def correction(dt,test,d,seed,m,features,label,interaction=True,clock_only=False):
 p=dt.p;active=m in TRAIN
 if active:
  ex,w,_=latent(dt,d,seed,m)
 else:
  ex=construct(dt,m,seed);w=np.ones((len(ex.days),1))
 days=np.array([o.i for o in test]);jj=days-ex.first
 nm='Q-'+(TRAIN[m] if active else m)
 if not interaction:nm='Q-linear'
 if clock_only:nm='Q-clock';w=np.ones((len(ex.days),1))
 assert len(features)==len(ex.days)==len(w)
 # Regress already matured relative ranks on the residual interaction features.
 dim=ex.d*(1+int(interaction));coef=np.zeros((len(w),dim));avail=np.zeros(len(w))
 for j,i in enumerate(ex.days):
  if i+21>=p.n:break
  y=label[i,ex.symbols[j]].astype(float)
  ok=np.isfinite(y)
  if ok.sum()<64:continue
  r=us(rankdata(y[ok],method='average'))
  Z=relative(ex.x[ex.off[j]:ex.off[j+1]],features[j],interaction)[ok]
  Z=Z-Z.mean(0)
  coef[j]=np.linalg.solve(Z.T@Z+len(Z)*np.eye(dim),Z.T@r)
  avail[j]=1.
 a=estimate(coef,avail,w)
 # At each of three dates, alter all outcomes still unknown and all future template assignments.
 maxerr=0.;response=1.e6
 for trial,j in enumerate(jj[[0,len(jj)//2,-2]]):
  rng=np.random.default_rng(2638+trial+seed)
  b=coef.copy();o=avail.copy();s=w.copy()
  b[j-20:]=rng.standard_normal(b[j-20:].shape);o[j-20:]=1
  s[j+1:]=rng.dirichlet(np.ones(w.shape[1]),len(w)-j-1)
  pert=estimate(b,o,s)
  gap=abs(pert[:j+1]-a[:j+1]).max();future=abs(pert[j+1]-a[j+1]).max()
  maxerr=max(maxerr,gap);response=min(response,future)
  assert gap<1.e-10 and future>1.e-10
  # Also reprice once via direct summation of mature dates, independent of the recursive implementation.
  l=np.arange(j-20)
  assert ex.days[l[-1]]+21==ex.days[j]
  bank=w[l]/w[l].sum(1,keepdims=True)
  weight=bank*avail[l,None]*(1.-2./61.)**(l[-1]-l[:,None])
  recovered=(w[j]/w[j].sum())@((weight.T@coef[l])/weight.sum(0)[:,None].clip(1.e-14))
  assert abs(recovered-a[j]).max()<1.e-9
 z=[];maxcorr=0.;active_days=0;weights=[]
 for j in jj:
  S=features[j]
  Z=relative(ex.x[ex.off[j]:ex.off[j+1]],S,interaction)
  corr=us(Z@a[j])
  if corr.std()>.99:active_days+=1
  maxcorr=max(maxcorr,float(np.abs(corr@us(S)/len(S)).max()))
  val=S.sum(1)
  z.append(normalized(val+corr));weights.append(float(np.corrcoef(val,z[-1])[0,1]))
 assert maxcorr<1.e-7 and active_days==len(test) and np.isfinite(weights).all()
 return nm,z,dict(perturbations=3,max_error=maxerr,response=response,nfeature=dim,days_with_signal=active_days,
                   max_corr=maxcorr,similarity=np.mean(weights),max_origin=p.d[days[-1]-21],exit=p.d[days[-1]])
