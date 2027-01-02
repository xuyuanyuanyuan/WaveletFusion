"""Function bodies loaded by fusion.bridge.funcs with an explicit namespace."""
def delayed(x,span=20,delay=2):
 """At origin t only use the most recent statistic from t-delay or earlier."""
 assert span>0 and delay>=1
 rate=2./(span+1.)
 return lfilter([0.]*delay+[rate],[1.,rate-1.],x,axis=0)
