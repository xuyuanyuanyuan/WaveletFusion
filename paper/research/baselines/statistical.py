"""Night-17 rolling and switching-regression baselines, with settlement-aware multi-source updates."""
from data import *
from itertools import product
from scipy.linalg import solve
from scipy.special import logsumexp
import argparse
STAT=OUT/'classical'
PEN=np.diag(np.r_[0.,np.ones(101)])
L=[5,10,20,40,60,120,240,480]
REG=[.0001,.001,.01,.03,.1,.3,1.,3.,10.,30.,100.]
GRIDIC=[(n,h,t,g) for n,t,g in product(L[1:],['ic','rank'],[.05,.1,.2,.4,.8,1.,1.5,2.]) for h in (0,n/3)]
def origin(src,tgt,days):
 # Availability at signal: same market open prices by that day's close. Across
 # regions use only prior calendar dates. Same CN time zone shares the same close.
 same=(src.key=='C')==(tgt.key=='C')
 end=np.searchsorted(src.d,tgt.d[days],side='right' if same else 'left')-2
 # end excludes itself: last label is from origin end-1 with exit end+1
 assert np.all(src.d[end+1]<=tgt.d[days]) and (same or np.all(src.d[end+1]<tgt.d[days]))
 assert np.all(end>src.start)
 return end
def stats_day(p,day,b):
 s=p.stats()
 return (np.einsum('ki,ij,kj->k',b,s['g'][day],b,optimize=True)-2*b@s['h'][day]+s['yy'][day])/s['n'][day]
def windows(src,t,phase,Ls):
 a=t.step(phase)
 ends={p.key:origin(p,t,a) for p in src}
 # True joint cross-sectional objective, all source market-days in the recent window.
 for l in Ls:
  seqs={p.key:(np.maximum(ends[p.key]-l,p.start),ends[p.key]) for p in src}
  yield l,seqs
def ridge_grid(src,t,phase,lookbacks=L,reg=REG):
 out={}
 for l,seqs in windows(src,t,phase,lookbacks):
  stores=[p.stats() for p in src]
  coeff=[];g=np.zeros((102,102));h=np.zeros(102);n=0
  last={}
  for j,day in enumerate(t.step(phase)):
   for p,s in zip(src,stores):
    beg,end=(x[j] for x in seqs[p.key]);b0,e0=last.get(p.key,(beg,beg))
    if b0!=beg:g-=s['g'][b0:beg].sum(0);h-=s['h'][b0:beg].sum(0);n-=s['n'][b0:beg].sum()
    if e0!=end:g+=s['g'][e0:end].sum(0);h+=s['h'][e0:end].sum(0);n+=s['n'][e0:end].sum()
    last[p.key]=(beg,end)
   coeff.append([solve(g+(n*r)*PEN,h,assume_a='pos',check_finite=False) for r in reg])
  out.update({(l,r):np.array(coeff)[:,i] for i,r in enumerate(reg)})
 return out
def ic_grid(src,t,phase,params=GRIDIC):
 vals={};out={}
 for l,seqs in windows(src,t,phase,sorted({k[0] for k in params})):
  for ll,h,kind,gain in params:
   if l!=ll:continue
   key=(l,h,kind)
   if key not in vals:
    rows=[]
    for j in range(len(t.step(phase))):
     numer=np.zeros(103);denom=0
     for p in src:
      s=p.stats();a,b=(x[j] for x in seqs[p.key])
      w=np.exp2(np.arange(1-(b-a),1)/h) if h else np.ones(b-a)
      numer[:101]+=w@s[kind][a:b];numer[101]+=w@s['market'][a:b];numer[102]+=w@s['sig'][a:b];denom+=w.sum()
     raw=numer[:101];rows.append(np.r_[numer[101]/denom,raw*(numer[102]/denom)/max(np.abs(raw).sum(),1e-14)])
    vals[key]=np.stack(rows)
   v=vals[key].copy();v[:,1:]*=gain
   out[key+(gain,)]=v
 return out
def forward(score,P,posterior=False):
 k=score.shape[1];shift=score.max(1);e=np.exp(np.maximum(-700,score-shift[:,None]))
 a=np.zeros_like(score);scale=np.empty(len(e))
 prev=np.ones(k)/k
 for i,row in enumerate(e):
  q=prev*row;scale[i]=q.sum();a[i]=q/scale[i];prev=a[i]@P
 if posterior:return a
 back=np.ones_like(a)
 for i in range(len(a)-2,-1,-1):
  back[i]=P@(e[i+1]*back[i+1])/scale[i+1]
 g=a*back;g/=g.sum(1,keepdims=True)
 pairs=(a[:-1].T@((e[1:]*back[1:])/scale[1:,None]))*P
 return float((np.log(scale)+shift).sum()),g,pairs
def emission(s,c,var):
 a,b,y,n=s['g'],s['h'],s['yy'],s['n']
 loss=y[:,None]-2*b@c.T+a.reshape(len(n),-1)@(c[:,:,None]*c[:,None,:]).reshape(len(c),-1).T
 return -.5*(loss/var+n[:,None]*np.log(2*np.pi*var))
def markov_data(src,phase):
 lengths=[];rows=[];parts=[]
 for p in src:
  ix=p.train(phase);s=p.stats()
  parts.append({k:v[ix] for k,v in s.items() if k not in ('ic','rank')})
  lengths.append(len(ix))
 summary={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
 summary['groups']=np.split(np.arange(sum(lengths)),np.cumsum(lengths)[:-1])
 return summary
def estimate(d,k,lam,init,epochs):
 # Conditional linear Gaussian emissions, independent sequences with common regimes.
 n=d['n'];T=len(n);G=d['g'].reshape(T,-1);H=d['h']
 sortby=[d['market'],d['sig'],np.random.default_rng(17).normal(size=T)][init]
 g=np.eye(k)[np.argsort(np.argsort(sortby))*k//T]*.95+.05/k
 pair=sum(g[o[:-1]].T@g[o[1:]] for o in d['groups'])
 last=-np.inf
 for epoch in range(epochs):
  sz=g.T@n;gg=(g.T@G).reshape(k,102,102);hh=g.T@H
  c=np.stack([solve(a+(m*lam)*PEN,b,assume_a='pos',check_finite=False) if lam else np.linalg.lstsq(a,b,rcond=1e-12)[0] for a,b,m in zip(gg,hh,sz)])
  var=(g.T@d['yy']-2*(c*hh).sum(1)+np.einsum('ki,kij,kj->k',c,gg,c))/sz.clip(1.e-14)
  var=np.maximum(var,1.e-10)
  eps=1.e-6 if lam else np.finfo(float).eps
  P=(pair+eps)/(pair.sum(1,keepdims=True)+eps*k)
  s=emission(d,c,var);par=[forward(s[o],P) for o in d['groups']]
  ll=sum(x[0] for x in par);g2=np.concatenate([x[1] for x in par]);pair=sum(x[2] for x in par)
  if np.max(np.abs(g2-g))<1e-6 or sz.min()<1 or abs(ll-last)<1e-6:break
  last=ll;g=g2
 return dict(coef=c,var=var,P=P,ll=ll,iterations=epoch+1,init=init,minobs=float(sz.min()))
def fit_markov(src,phase,params):
 d=markov_data(src,phase)
 for k,r in params:
  fits=[estimate(d,k,r,j,80 if r else 240) for j in range(3)]
  valid=[f for f in fits if f['minobs']>=100 and np.isfinite(f['ll'])]
  if not valid:raise RuntimeError((k,r,'no valid initialization'))
  best=max(valid,key=lambda f:f['ll'])
  yield (k,r),best
def switch(pools,t,phase,m):
 days=t.step(phase);P=m['P'];pr=[]
 for p in pools:
  end=origin(p,t,days); ix=slice(p.start,int(max(end)))
  d={k:v[ix] for k,v in p.stats().items()}
  post=forward(emission(d,m['coef'],m['var']),P,True)
  # Last seen label i-2 -> i-1 (not settled) -> i (prediction).
  pr.append(post[end-1-p.start]@P@P)
 w=np.mean(pr,axis=0);assert abs(w.sum(1)-1).max()<1e-8
 return w@m['coef']
def grid_loss(t,grid):
 a=t.step('val')[:-1]
 # Evaluation label exits at the second open, so the last signal of H1 is not used.
 assert t.d[a[-1]+2]<=PERIOD['val'][1]
 arr=np.stack(list(grid.values()),1)
 errors=np.array([stats_day(t,i,b) for i,b in zip(a,arr)])
 return errors.mean(0)
def save(t,src,method,grid,meta=None,existing=None):
 direction=''.join(p.key for p in src)+'_'+t.key
 path=STAT/direction/method;path.mkdir(parents=True,exist_ok=True)
 losses=grid_loss(t,grid);keys=list(grid);idx=losses.argmin();cfg=keys[idx]
 rows=[dict(direction=direction,model=method,param=json.dumps(c),val_mse=v,selected=i==idx,**(meta[c] if meta else {})) for i,(c,v) in enumerate(zip(keys,losses))]
 csv(rows,path/'validation.csv')
 if method in ('ridge','ic'):
  fn=(lambda phase:ridge_grid(src,t,phase,[cfg[0]],[cfg[1]])[cfg]) if method=='ridge' else (lambda phase:ic_grid(src,t,phase,[cfg])[cfg])
  b={ph:fn(ph) for ph in ('year','ext')}
 else:
  if cfg not in existing:existing[cfg]=next(fit_markov(src,'year',[cfg]))[1]
  m=existing[cfg];np.savez(path/'fit.npz',**m);b={ph:switch(src,t,ph,m) for ph in ('year','ext')}
 b['val']=grid[cfg]
 np.savez(path/'coef.npz',**b)
 write_json(path/'lock.json',dict(direction=direction,model=method,selected=cfg,objective='val daily MSE of next open to following open',n=len(keys),loss=losses[idx]))
 log(direction,method,len(keys),'selected',cfg,round(float(losses[idx]),9))
def run(sources,mode='all'):
 pools={a:Pool(a) for a in 'ABC'}
 for ss in sources:
  src=[pools[a] for a in ss];tgts=[pools[a] for a in DIRS[ss]]
  def missing(t,m):return not (STAT/(ss+'_'+t.key)/m/'lock.json').exists()
  if mode in ('all','linear'):
   for t in tgts:
    for key,maker in [('ridge',ridge_grid),('ic',ic_grid)]:
     if missing(t,key):
      g=maker(src,t,'val');save(t,src,key,g);del g;gc.collect()
  if mode in ('all','markov'):
   for name,rs in [('ms',[0.]),('mr',[.0001,.001,.01,.1,1.,10.])]:
    need=[t for t in tgts if missing(t,name)]
    if not need:continue
    cfgs=list(product([2,3,5],rs));mx={t.key:{} for t in need};info={};exist={}
    for key,m in fit_markov(src,'val',cfgs):
     info[key]={k:m[k] for k in ('ll','iterations','init','minobs')}
     for t in need:mx[t.key][key]=switch(src,t,'val',m)
     log(ss,name,'fit',key,'EM',m['iterations'])
    for t in need:save(t,src,name,mx[t.key],info,exist)
  gc.collect()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--mode',default='all');a.add_argument('--src',nargs='+',default=list(DIRS))
 args=a.parse_args();run(args.src,args.mode)
