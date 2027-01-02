"""Loaded with the rolling routines defined in fj_inputs.covariates."""
def covariates(t):
 p=pd.Series(t['benchmark'])
 r=np.log(p/p.shift()); v20=r.rolling(20).std();v5=r.rolling(5).std()
 v=[np.log(v20),np.log(v5/v20),np.log(p/p.shift(20))/(np.sqrt(20)*v20),1-p/p.rolling(60).max()]
 live=t['live'];ok=t['valid']
 ret=t['close']/previous(t['close'])-1
 size=t['amount']; cc=t['close'];mp=roll(cc,20)
 a5,a20=roll(size,5),roll(size,20)
 with np.errstate(invalid='ignore',divide='ignore'):
  ill=roll(np.abs(ret)/np.where(size>0,size,np.nan),20)
 cov=np.full((len(p),8),np.nan);cov[:,:4]=np.array(v).T
 for j in range(60,len(p)):
  m=ok[j];a=m&np.isfinite(a5[j])&np.isfinite(a20[j]);b=m&np.isfinite(mp[j])&np.isfinite(cc[j])
  if min(a.sum(),b.sum())<50:continue
  cov[j,4]=np.log(np.nanmedian(ill[j,m]))
  cov[j,5]=np.log(a5[j,a].sum()/a20[j,a].sum())
  cov[j,6]=np.mean(cc[j,b]>mp[j,b])
  x=ret[j-59:j+1,m]
  x=x[:,np.isfinite(x).all(0)];x=x[:,x.std(0,ddof=1)>1.e-12]
  n=x.shape[1]
  if n<50:continue
  z=(x-x.mean(0))/x.std(0,ddof=1)
  cov[j,7]=((z.sum(1)**2).sum()/59-n)/n/(n-1)
 return cov
