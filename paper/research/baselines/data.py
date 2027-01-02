"""Daily panels and execution-aligned targets, no information from future masks in score generation."""
import os,sys,hashlib,json,time,gc,warnings
from pathlib import Path
HERE=Path(__file__).resolve().parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','POLARS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('CUDA_CACHE_PATH',str(HERE/'cache/compute'))
os.environ.setdefault('TORCH_HOME',str(HERE/'cache/torch'))
BASE=Path(os.environ.get('NIGHT_ROOT',HERE.parent/'inputs'))
MAIN=BASE/'main'; DATA=MAIN/'latest'; PANEL=DATA/'panels'
OLD=BASE/'work/night17/impl'
SOURCE=Path(os.getenv('WF_ADAPTERS',HERE.parent/'adapters'))
JPATH=HERE.parent/'factor_jepa_discovery_20261213/je_tum_v2'
sys.path.insert(0,str(HERE/'vendor'))
sys.path.append(str(MAIN/'deps'))
import numpy as np,pandas as pd
from scipy.stats import rankdata
OUT=HERE/'results'; CACHE=HERE/'cache'
for q in [OUT,CACHE,CACHE/'compute',HERE/'log']:q.mkdir(exist_ok=True,parents=True)
POOLS=dict(A='CSI300',B='CSI500',C='SP500')
DIRS={'A':'A','B':'B','C':'C'}
RUNS=[s+'_'+t for s,r in DIRS.items() for t in r]
SEEDS=[17,29,43]
PERIOD=dict(val=('2025-01-01','2025-06-30'),year=('2025-07-01','2026-06-30'),ext=('2026-07-01','2026-12-16'))
CUT=dict(val='2024-12-30',year='2025-06-27',ext='2025-06-27')
START='2023-09-27'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(p,d):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8');tmp.replace(p)
def log(*a):print(time.strftime('%m-%d %H:%M:%S'),*a,flush=True)
def csv(df,p):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.inprogress.csv')
 pd.DataFrame(df).to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(p)
def rank(x,axis=-1):return rankdata(x,axis=axis)
def zscore(x,axis=-1,eps=1e-8):
 return (x-x.mean(axis=axis,keepdims=True))/np.maximum(x.std(axis=axis,keepdims=True),eps)
def corr(x,y):
 a=x-x.mean(0); b=y-y.mean()
 return (a.T@b)/np.maximum(1.e-15,np.sqrt((a*a).sum(0)*(b@b)))
def bench_cn(d,m):
 p=DATA/'data/cn/benchmark'
 suffix='00300' if m=='CSI300' else '00905'
 def get(code):
  f=p/(code+suffix+'.json')
  q=pd.DataFrame(json.loads(f.read_bytes())['data'])
  return q.set_index(pd.to_datetime(q.tradeDate,format='%Y%m%d')).close.reindex(pd.DatetimeIndex(d['date'])).to_numpy(float)
 assert abs(get('0')-d['benchmark']).max()<=.05
 d['benchmark_tr']=get('H')
class Pool:
 def __init__(self,key,full=False):
  self.key=key; self.m=POOLS[key];p=self.p=PANEL/self.m
  keys='date symbol member live valid buy sell overnight intraday cashadj ret raw_open raw_close benchmark benchmark_tr'.split()
  with np.load(p/'tape.npz',allow_pickle=False) as f:
   d=self.t={k:f[k] for k in (f.files if full else keys)}
  if key!='C':bench_cn(d,self.m)
  assert (d['benchmark_tr']>0).all() and np.isfinite(d['benchmark_tr']).all()
  self.d=d['date']; self.n=len(self.d)
  self.X=np.load(p/'exposure.npy','r')
  self.row=np.load(p/'rows.npy','r')
  self.fst=int(np.where((self.row>=0).any(1))[0][0])
  assert np.all((self.row>=0)[self.fst:]==d['valid'][self.fst:]);assert self.d[self.fst]=='2023-06-26'
  assert np.all(~d['buy']|d['live']) and np.all(~d['sell']|d['live'])
  # Execution risk control: no new positions outside the roster at the opening auction.
  # Unavailable order amounts remain cash. The closing forecast never sees tomorrow's roster.
  d['withdrawn']=d['buy']&~d['member']
  d['buy'] &= d['member']
  self.ids=[np.flatnonzero(i>=0) for i in self.row]
  self.start=int(self.d.searchsorted(START))
  self.globaldays=(self.d.astype('datetime64[D]')-np.datetime64('2022-01-01')).astype('i4')
  self.y=self.labels(1)
 def step(self,phase):
  lo,hi=PERIOD[phase]; r=np.flatnonzero((self.d>=lo)&(self.d<=hi))-1
  assert len(r)>0 and (np.diff(r)==1).all() and self.d[r[0]]>=CUT[phase]
  return r
 def train(self,phase,horizon=1):
  # origin i -> exit i+h+1, never cross the fit cutoff even for secondary objectives
  last=int(self.d.searchsorted(CUT[phase],side='right')-1)
  r=np.arange(self.start,last-horizon)
  assert self.d[r[-1]+horizon+1]<=CUT[phase]
  return r
 def x(self,i,wide=True):
  a=self.X[self.row[i,self.ids[i]]]
  return a.astype('f8') if wide else a
 def labels(self,h=1):
  # Buy at the next open. Intermediate dividends are held as cash. At exit open
  # an ex dividend distribution on the old position is included as a receivable.
  d=self.t;end=self.n-h-1; b=np.arange(1,end+1)
  value=d['intraday'][1:end+1].copy();cash=np.zeros_like(value)
  for j in range(1,h+1):
   cash+=value*d['cashadj'][j+1:end+j+1]
   value*=d['overnight'][j+1:end+j+1]
   if j<h:value*=d['intraday'][j+1:end+j+1]
  y=np.full(self.row.shape,np.nan,dtype=np.float32)
  ok=(self.row[:end]>=0)&d['live'][b]&d['live'][b+h]
  y[:end]=np.where(ok,value+cash-1,np.nan)
  return y
 def by_date(self,phase,keys=None):
  keys=keys or ('symbol','raw_close','ret')
  return self.step(phase)
 def stats(self):
  if not hasattr(self,'st'):
   self.st={k:np.load(CACHE/(self.key+'_'+k+'.npy'),'r') for k in ['g','h','yy','n','ic','rank','market','sig']}
  return self.st
def calc_stats(p):
 dims=dict(g=(102,102),h=(102,),yy=(),n=(),ic=(101,),rank=(101,),market=(),sig=())
 st={k:np.lib.format.open_memmap(CACHE/(p.key+'_'+k+'.npy'),mode='w+',dtype='f8',shape=(p.n,*sh)) for k,sh in dims.items()}
 for i in range(p.fst,p.n-2):
  y=p.y[i,p.ids[i]].astype(float);ok=np.isfinite(y);x=p.x(i)
  assert np.isfinite(x).all() and len(x)>200
  x=x[ok];y=y[ok]
  assert len(y)>200
  st['ic'][i]=corr(x,y);st['rank'][i]=corr(rank(x,0),rank(y,0))
  z=np.column_stack([np.ones(len(y)),x])
  st['g'][i]=z.T@z;st['h'][i]=z.T@y;st['yy'][i]=y@y;st['n'][i]=len(y)
  st['market'][i]=y.mean();st['sig'][i]=y.std()
 for x in st.values():x.flush()
def news(p):
 path=DATA/'data/news'
 meta=pd.read_csv(path/'article_manifest.csv',keep_default_na=False)
 em=np.load(path/'qwen_256.npy','r')
 assert len(meta)==len(em) and meta.text_sha256.nunique()==len(meta)
 us=p.key=='C'; tz='America/New_York' if us else 'Asia/Shanghai'
 sub=meta[meta.market==('US' if us else 'CN')]
 times=pd.to_datetime(sub.usable_at,utc=True,format='mixed')
 bound=pd.to_datetime(sub.availability_bound,utc=True,format='mixed')
 assert ((times-bound)>=pd.Timedelta(days=1)).all() and times.is_monotonic_increasing
 cuts=(pd.DatetimeIndex(p.d)+pd.Timedelta(hours=18)).tz_localize(tz)
 out=[]; ids=np.full((p.n,22),-1,'i4')
 for i,c in enumerate(cuts):
  use=sub.index[(times<=c)&(times>c-pd.Timedelta(days=30))][-22:]
  if len(use):
   assert ((c-bound.loc[use])>=pd.Timedelta(days=1)).all()
   ids[i,:len(use)]=use
  out.append(dict(market=p.key,origin=p.d[i],cutoff=c.isoformat(),articles=len(use),last_available=times.loc[use[-1]].isoformat() if len(use) else ''))
 csv(out,OUT/(p.key+'_news_times.csv'));np.save(CACHE/(p.key+'_news_idx.npy'),ids)
 return ids
def audit(p):
 d=p.t; path=p.p; k=p.key; meta=json.loads((path/'factor_progress.json').read_bytes())
 sums={f:sha(path/f) for f in ('tape.npz','rows.npy','exposure.npy','availability.npy','provenance.json')}
 assert meta['tape']==sums['tape.npz'] and meta['end']==p.n
 assert (abs(d['ret']-(d['overnight']*d['intraday']+d['cashadj']-1))<1.e-10).all()
 if k!='C':
  with np.load(path/'limits.npz') as z:
   hi=z['upper'];lo=z['lower']
   assert not np.any(d['member']&d['buy']&(d['raw_open']>=hi-1e-7))
   assert not np.any(d['member']&d['sell']&(d['raw_open']<=lo+1e-7))
   assert np.isfinite(hi[d['member']&d['live']]).all() and np.isfinite(lo[d['member']&d['live']]).all()
 else:
  with np.load(path/'corp.npz') as z:age=z['cap_age']
  assert np.nanmin(age)>0
 ids=news(p);report=[];counts=np.load(path/'availability.npy')
 for phase in PERIOD:
  a=p.step(phase);b=a+1;train=p.train(phase);v=d['valid'][a];member=d['member'][b]
  raw=counts[a].sum(0)/v.sum()
  row=dict(pool=k,period=phase,days=len(a),first_origin=p.d[a[0]],first_fill=p.d[b[0]],last_fill=p.d[b[-1]],train_origins=len(train),fit_first=p.d[train[0]],last_origin=p.d[train[-1]],last_exit=p.d[train[-1]+2],
           stocks=int(member.any(0).sum()),stockdays=int(member.sum()),min_count=int(member.sum(1).min()),max_count=int(member.sum(1).max()),
           unavailable=int((member&~d['live'][b]).sum()),origin_eligible=int(v.sum()),entry_removed=int((v&~member).sum()),excluded_labels=int((~np.isfinite(p.y[a[:-1]]) & v[:-1]).sum()),
           sector_ok=float((d['sector'][a][v]>=0).mean()),cap_ok=float((np.isfinite(d['cap'][a][v])&(d['cap'][a][v]>0)).mean()),
           factors_covered=int((raw>0).sum()),median_raw_avail=float(np.median(raw)),effective_features=int((p.X[p.row[a][v][:3000]].std(0)>1e-6).sum()),
           news_days=int((ids[a]>=0).any(1).sum()),news_unique=int(len(np.unique(ids[a][ids[a]>=0]))),news_empty=int((ids[a]<0).all(1).sum()))
  report.append(row);log('audit',k,phase,'returns',len(a),'symbols',row['stocks'],'news blank',row['news_empty'],'features',row['effective_features'])
 write_json(OUT/(k+'_fingerprint.json'),dict(tape=sums,progress=meta))
 return report
if __name__=='__main__':
 records=[]
 for key in POOLS:
  p=Pool(key,True);calc_stats(p);del p;gc.collect()
 (OUT/'readout').mkdir(exist_ok=True)
 log('Inputs prepared')
