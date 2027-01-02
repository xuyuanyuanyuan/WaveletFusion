"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def unit0(x):
 x=np.asarray(x,dtype='f8')
 if x.std()<1.e-10:return np.zeros_like(x)
 return zscore(x)

def trend_at(t,i,ids,groups):
 own=np.zeros(len(ids));seen=np.zeros(len(ids))
 for h in [20,60,120,240]:
  a=i+1-5-h;b=i+1-5
  assert a>=0 and b<=i
  q=t['ret'][a:b,ids];eligible=t['live'][a:b,ids].sum(0)>=.8*h
  value=np.log1p(q.clip(-.99999)).sum(0)
  if eligible.sum()<2:continue
  u=value[eligible]
  own[eligible]+=unit0(u.clip(*np.quantile(u,[.01,.99])))
  seen[eligible]+=1
 count=seen>0
 own[count]=unit0(own[count]/seen[count])
 known=(groups>=0)&count
 g=groups[known].astype('i4')
 other=np.zeros_like(own)
 if len(g)>0:
  total=np.bincount(g,weights=own[known])[g]-own[known]
  n=np.bincount(g)[g]-1
  other[known]=unit0(total/(n+5.))
 return own,other
