"""Read-only bridge to the evening research engine. No WMS forecasts required."""
import os, sys, ast, hashlib, json, time, gc
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','POLARS_NUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_CACHE_DISABLE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parent
REF=Path(os.getenv('FJEPA_REF',ROOT.parent/'baselines'))
RD=REF/'results/readout'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
VIZ=Path(os.getenv('FUSION_STORE',ROOT/'store'))
VIZ.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(REF))
from data import Pool, POOLS, SEEDS, PERIOD, CUT, BASE, CACHE, DATA, zscore, corr, sha, log, np, pd
from duo_audit import Account, execute, risk_load, NS, build_risk, series, fund, quadratic
from allocate import stats, ar, sr, mdd
from scipy.stats import rankdata
from scipy.signal import lfilter
from collections import defaultdict
DIRS=['A_A','B_B','C_C','A_C','B_C','AB_C','C_A','C_B','ABC_A','ABC_B','ABC_C']
SRCS=['A','B','C','AB','ABC']
def funcs(file,names,**extra):
    # Load only mathematical functions to avoid external module startup writes.
    path=REF/(file+'.py')
    defs=[n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name in names.split()]
    assert len(defs)==len(names.split()),(file,names)
    env=dict(globals(),**extra)
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),env)
    return NS(**{n:env[n] for n in names.split()})
ops=funcs('duo_open','normalized runbook checksum')
trend=funcs('sector_trial','unit0 trend_at')
nws=funcs('matched_news','normalized evaluate_day shifted')
def write(df,path):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial'+path.suffix)
    pd.DataFrame(df).to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g')
    tmp.replace(path)
def save(path,**data):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(path)
def dump(obj,path):
    path=Path(path)
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
    tmp.replace(path)
def lock(name,info):
    dest=OUT/(name+'.json')
    if dest.exists():
        assert json.loads(dest.read_text(encoding='utf8'))==json.loads(json.dumps(info,default=str)),name
    else: dump(info,dest)
def refset():
    clos=pd.read_csv(RD/'closing_table.csv')
    cmp=pd.read_csv(RD/'closing_comparisons.csv')
    assert len(clos)==4851 and len(cmp)==4752
    refs=[]
    for (phase,d),q in clos.groupby(['phase','direction']):
        assert len(q)==147
        for code,arm,scope in [('text33','text','controls33'),('plain33','common','controls33'),('text20','text','market20'),('all49','any','all')]:
            row=dict(phase=phase,direction=d,ref=code)
            sel=cmp[(cmp.phase==phase)&(cmp.direction==d)&(cmp.arm==arm)&(cmp.scope==scope)]
            for metric in ['ar','sharpe','total']:
                if arm=='any':
                    top=q.loc[q[metric].idxmax()]
                    row[metric]=top[metric]
                    row[metric+'_name']=top.model+'@'+top.arm
                else:
                    assert sel[metric+'_best'].nunique()==1
                    t=sel.iloc[0]
                    ref=t[metric+'_ref']
                    v=q[(q.arm==arm)&(q.model==ref)].iloc[0]
                    assert abs(t[metric+'_best']-v[metric])<1e-8
                    row[metric]=v[metric];row[metric+'_name']=ref
            refs.append(row)
    return pd.DataFrame(refs)
def dates(p,phase):
    if phase=='full': return np.r_[p.step('year'),p.step('ext')]
    if phase=='dev': return np.arange(p.d.searchsorted('2024-07-01')-1,p.step('val')[-1]+1)
    if phase=='aligned':
        doc=json.loads((REF/'results/duo'/f'{p.key}_lock.json').read_text())
        a=p.d.searchsorted(doc['signal_first'])
        return np.arange(a,a+doc['n'])
    return p.step(phase)
def policy(p):
    lv={'A':'d120b2.0','B':'d120b1.8','C':'constant'}[p.key]
    if lv=='constant': return np.ones(p.n)
    x=series('disp',build_risk(p),int(lv[1:4]))
    q=x.shift(1).rolling(240,min_periods=240)
    lo=q.quantile(.25);hi=q.quantile(.75)
    d=((x-lo)/(hi-lo).clip(1.e-12)).clip(0.,1.).to_numpy()
    a=float(lv.split('b')[1])
    b=round(2-a,1)
    return a-(a-b)*d
def observations(p,days,lv=None,gamma=.018):
    obs=[]
    if lv is None: lv=policy(p)
    for i in days:
        ids=p.ids[i]
        b=p.t['benchmark_tr'][i-60:i+1]
        r=b[1:]/b[:-1]-1
        r-=r.mean()
        beta=np.clip(r@p.t['ret'][i-59:i+1,ids]/max(r@r,1.e-14),-1.,3.)
        a=NS(i=i,ids=ids,beta=beta,level=lv[i])
        a.expo={0.:risk_load(a,a.level,gamma,0.)}
        obs.append(a)
    return obs
def original(p,days,z,lv=None,scale=6.,curv=.010,gamma=.018,obs=None):
    if obs is None:obs=observations(p,days,lv,gamma)
    scores=[ops.normalized(x) for x in z]
    df,err=ops.runbook(p,obs,scores,(scale,curv,0.))
    assert (df.origin.values==p.d[days]).all() and (df.date.values==p.d[days+1]).all() and err<1e-9
    return df
def headlines(p,days):
    pos=np.load(CACHE/(p.key+'_news_idx.npy'))
    archive=np.load(DATA/'data/news/qwen_256.npy')
    articles=[set(int(v) for v in row if v>=0) for row in pos]
    query=nws.normalized(np.stack([archive[sorted(r)].astype(float).mean(0) if r else np.zeros(256) for r in articles]))
    x=np.load(CACHE/(p.key+'_ic.npy'))
    out=[]
    for i in days:
        val=nws.evaluate_day(articles,query,x,i)
        if val is None: out.append(None)
        else:
            sel,n,b,e=val
            assert sel[-1]+2<=i
            out.append(zscore(p.x(i)@b.T,axis=0,eps=1.e-12))
    return out
def news_score(z,vecs,j=1):
    return [ops.normalized(nws.shifted(ops.normalized(x),v,j)) if v is not None else ops.normalized(x) for x,v in zip(z,vecs)]
def periods(p,df):
    n=len(p.step('year'))
    assert len(df)==n+len(p.step('ext'))
    return {tag:stats(df.iloc[s]) for tag,s in [('year',slice(n)),('second',slice(n,None)),('full',slice(None))]}
def check_book(p,df,name,arm,table):
    rows=[]
    for phase,vals in periods(p,df).items():
        r=table[(table.direction==p.key+'_'+p.key)&(table.phase==phase)&(table.model==name)&(table.arm==arm)].iloc[0]
        gap=max(abs(r[x]-vals[x]) for x in ['ar','total','sharpe','beta','mdd'])
        assert gap<1e-7,(p.key,phase,name,arm,gap,vals['ar'],r.ar)
        rows.append(dict(pool=p.key,model=name,arm=arm,phase=phase,error=gap,**vals))
    return rows
def tests():
    rec=[];refs=refset();write(refs,OUT/'references.csv')
    table=pd.read_csv(RD/'closing_table.csv')
    fingerprints=pd.read_csv(REF/'results/input_fingerprints.csv')
    checks=[]
    for k in POOLS:
        p=Pool(k)
        days=dates(p,'full')
        lv=policy(p)
        cal=pd.read_csv(RD/f'term_calendar_{k}.csv')
        assert np.allclose(cal.common,lv[days],rtol=0,atol=1e-10)
        obs=observations(p,days,lv)
        files=[p.p/s for s in ('tape.npz','rows.npy','exposure.npy')]
        if k=='A': files.extend([REF/'vendor/engine.py',BASE/'alloc/src/optimize.py'])
        for path in files:
            digest=sha(path)
            cand=fingerprints[fingerprints.hash_sha256==digest]
            assert len(cand)>0,(path,digest)
            checks.append(dict(file=str(path),sha256=digest))
        for name in ['NoScore','Beta60','StockTrend']:
            if name=='NoScore': z=[np.zeros(len(a.ids)) for a in obs]
            if name=='Beta60': z=[a.beta for a in obs]
            if name=='StockTrend': z=[trend.trend_at(p.t,a.i,a.ids,-np.ones(len(a.ids)))[0] for a in obs]
            df=original(p,days,z,obs=obs)
            rec+=check_book(p,df,name,'common',table)
            log(k,name,round(rec[-3]['ar'],4),round(rec[-3]['sharpe'],4),max(i['error'] for i in rec[-3:]))
        del p;gc.collect()
    write(checks,OUT/'source_checks.csv')
    write(rec,OUT/'replay.csv')
if __name__=='__main__': tests()
