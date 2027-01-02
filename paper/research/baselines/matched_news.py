"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def normalized(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)

def evaluate_day(articles,query,ic,i):
 if not articles[i]:return None
 # From signal i-253 to i-2 inclusive. Neither the response nor availability
 # of a still open label enters the set of reference days.
 valid=[j for j in range(max(0,i-253),i-1) if articles[j] and articles[j].isdisjoint(articles[i])]
 if len(valid)<20:return None
 distinct=set().union(*(articles[j] for j in valid))
 if len(distinct)<3:return None
 sel=np.array(valid)
 assert sel.max()+2<=i and distinct.isdisjoint(articles[i]) and len(sel)<=252
 cos=query[sel]@query[i]
 ranks=(rankdata(cos)-1)/(len(sel)-1)
 w=2.**(-(i-2-sel)/60.)
 weights=np.stack((w,w*4.**ranks))
 weights/=weights.sum(1,keepdims=True)
 assert np.isfinite(ic[sel]).all()
 return sel,len(distinct),weights@ic[sel],1./(weights**2).sum(1)

def shifted(z,a,j):
 if a is None:return z
 f=z.astype('f8')
 v=f.std()
 return f+.25*v*a[:,j] if v>1e-14 else z
