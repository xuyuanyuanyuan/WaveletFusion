"""Two matched controls with and without settled target-market feedback on the same factor library.
Fit the source coefficients over the same dates as Factor-JEPA's library block. Hold the source fit
fixed between annual and extension. At t observe open t, hence only use outcomes originating at t-2 or earlier.
"""
from statistical import grid_loss
from allocate import classical,account_path,evaluate,stats,STAT,MAP
from data import *
from scipy.linalg import solve
from fj_inputs import basis_fit,SPLIT
from types import SimpleNamespace as NS
from itertools import product
REG0=(.1,.25,1.,2.,5.,10.,50.)
REG1=(.25,1.,5.,20.)
SPAN=(20,60,120,240)
def setup(src,pools,ph):
 data={k:NS(p=pools[k],start=int(pools[k].d.searchsorted(SPLIT))) for k in src}
 coef=[basis_fit(data,src,ph,reg=r,h=1) for r in REG0]
 return np.stack([a for a,_ in coef]),coef[0][1]['cut']
def grid(t,ph,b,choices=None):
 days=t.step(ph)
 s=t.stats();start=t.d.searchsorted(SPLIT)
 full=choices is None
 choices=list(product(REG0,SPAN,REG1)) if full else [choices]
 grids={c:np.zeros((len(days),102)) for c in choices}
 for span in sorted({c[1] for c in choices}):
  h=np.zeros(101);g=np.zeros((101,101));mass=0.
  rate=2./(span+1)
  j=-1
  for i in range(start,days[-1]-1):
   # Center every day's moments before adding to the history. Missing outcomes are omitted.
   n=s['n'][i];assert n>0
   G=s['g'][i];H=s['h'][i]
   avg=G[0,1:]/n;cx=G[1:,1:]/n-np.outer(avg,avg);cy=H[1:]/n-avg*(H[0]/n)
   g*=1-rate;h*=1-rate;mass*=1-rate
   g+=rate*cx;h+=rate*cy;mass+=rate
   if i+2<days[0]:continue
   j+=1;assert i+2==days[j]
   for r in sorted({c[2] for c in choices if c[1]==span}):
    use=[c for c in choices if (c[1],c[2])==(span,r)]
    prior=b[[REG0.index(c[0]) for c in use]]
    z=solve(g+(r*mass+1.e-6)*np.eye(101),h[:,None]-g@prior.T,assume_a='pos',check_finite=False)
    for col,key in enumerate(use):grids[key][j,1:]=prior[col]+z[:,col]
  assert j==len(days)-1
 return grids
def constant(p,ph,b):
 return {reg:np.broadcast_to(np.r_[0.,v],(len(p.step(ph)),102)) for reg,v in zip(REG0,b)}
def fit(src,p,setup0,setup1):
 d=src+'_'+p.key
 b0,cut0=setup0;b1,cut1=setup1
 assert cut0<=CUT['val'] and cut1<=CUT['year']
 for tag in ('static','adapt'):
  path=STAT/d/tag;path.mkdir(parents=True,exist_ok=True)
  if not (path/'lock.json').exists():
   coeff=constant(p,'val',b0) if tag=='static' else grid(p,'val',b0)
   vals=grid_loss(p,coeff)
   best=int(np.argmin(vals));selected=list(coeff)[best]
   out=[dict(model=tag,direction=d,param=json.dumps(k),val_mse=vals[i],selected=int(i==best)) for i,k in enumerate(coeff)]
   csv(out,path/'validation.csv')
   annual={'val':coeff[selected]}
   for phase in ['year','ext']:
    annual[phase]=(constant(p,phase,b1) if tag=='static' else grid(p,phase,b1,selected))[selected]
   np.savez_compressed(path/'coef.npz',**annual)
   write_json(path/'lock.json',dict(direction=d,model=tag,selected=selected,n=len(vals),loss=float(vals[best]),
       objective='validation daily MSE',source_start=SPLIT,cutval=cut0,cutyear=cut1,last_target_offset=2 if tag=='adapt' else None))
  classical(src,p,tag)
  v=json.loads((account_path(MAP[tag],src,p)/'year_0.json').read_text())
  log(d,tag,'AR SR beta',np.round([v['ar'],v['sharpe'],v['beta']],3))
 # Same prior, same portfolio scale. Isolate the effect of updating target residuals.
 f=STAT/d/'adapt';s=json.loads((f/'lock.json').read_text())['selected'][0]
 report=[]
 for ph in ['year','ext']:
  row=json.loads((account_path(MAP['adapt'],src,p)/(ph+'_0.json')).read_text())
  raw=[p.x(i)@b1[REG0.index(s)] for i in p.step(ph)]
  fixed=stats(evaluate(p,ph,raw,row['config']))
  out=dict(direction=d,phase=ph,reg=s,scale=row['config'])
  for k in ('ar','sharpe','mdd','to','beta'):
   out[k+'_fixed']=fixed[k];out[k+'_updated']=row[k];out[k+'_gain']=row[k]-fixed[k]
  report.append(out)
 csv(report,f/'target_feedback.csv')
 return report
def main():
 pools={k:Pool(k) for k in POOLS};out=[]
 # Rebuild the large second-moment scratch table in RAM, one market at a time.
 setups={s:(setup(s,pools,'val'),setup(s,pools,'year')) for s in DIRS}
 for t,p in pools.items():
  p.st={k:np.load(CACHE/(t+'_'+k+'.npy'),'r') for k in ['h','n','yy']}
  p.st['g']=np.zeros((p.n,102,102),dtype='f8')
  for i in range(p.d.searchsorted(SPLIT),p.n-2):
   y=p.y[i,p.ids[i]];ok=np.isfinite(y)
   x=p.x(i)[ok];z=np.column_stack((np.ones(len(x)),x))
   assert len(x)==p.st['n'][i] and np.max(abs(z.T@y[ok].astype(float)-p.st['h'][i]))<1.e-8
   p.st['g'][i]=z.T@z
  for s,ts in DIRS.items():
   if t in ts:out.extend(fit(s,p,*setups[s]))
  del p.st
 csv(out,OUT/'readout/target_feedback.csv')
if __name__=='__main__':main()
