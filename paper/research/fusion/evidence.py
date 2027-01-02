"""Path and summary readers that work from a copy with numpy and pandas only."""
from pathlib import Path
import numpy as np,pandas as pd,json,os,hashlib
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
DEF=ROOT/'store'
STORE=Path(os.getenv('FUSION_STORE',DEF))
SEEDS=[17,29,43]
DIRS=['A_A','B_B','C_C','A_C','B_C','AB_C','C_A','C_B','ABC_A','ABC_B','ABC_C']
PHASES=['year','second','full']
MARKETS={'A':'沪深300','B':'中证500','C':'标普500'}
LABELS=dict(year='首年',second='追加期',full='连续全程')
BENCH={'filed':'filed_all49','matched':'matched_all49','blend':'context_all49','shared':'shared_all49'}
def direction(s):
    a,b=s.split('_')
    return '+'.join(a)+'→'+b
def read(name):
    p=OUT/name
    if not p.exists() and (STORE/'early_grids'/name).exists():p=STORE/'early_grids'/name
    return pd.read_csv(p if p.exists() else STORE/name,encoding='utf-8-sig')
def obj(n):return json.loads((OUT/(n+'.json')).read_text(encoding='utf8'))
def contents(n):
    with np.load(STORE/f'{n}.npz',allow_pickle=False) as q:return {k:q[k] for k in q.files}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slices(n):
    return dict(year=slice(0,n),second=slice(n,None),full=slice(None))
def frame(x):
    return x if x.ndim==2 else x[:,None]
def expand(x,di,nm):
    k='fixed_'+di[-1]+'__0__'+nm
    if k in x:return frame(x[k])
    return np.column_stack([x[f'{di}__{s}__{nm}'] for s in SEEDS])
def performance(x,m):
    x=frame(x)
    assert len(x)==len(m) and np.isfinite(x).all() and x.min()>-1
    nav=np.vstack([np.ones((1,x.shape[1])),np.cumprod(1+x,axis=0)])
    std=x.std(0,ddof=1);avg=x.mean(0)
    beta=(m-m.mean())@x/np.sum((m-m.mean())**2)
    stat=dict(ar=100*(nav[-1]**(252/len(x))-1),sr=np.sqrt(252)*avg/std,
        total=100*(nav[-1]-1),mdd=100*(1-nav/np.maximum.accumulate(nav,axis=0)).max(0),
        vol=np.sqrt(252)*std*100,beta=beta,alpha=(avg-beta*m.mean())*25200)
    return {k:float(v.mean()) for k,v in stat.items()}
def entries():
    return read('updated_metrics.csv.gz').query("variant=='main' and policy=='switch'").copy()
def bydir():
    y=entries()
    return y.groupby(['direction','phase'],as_index=False)[['ar','sr','total','mdd','vol','beta','alpha','to','cost','ri5','ri20','ls5','ls20']].mean()
def all_tables():
    d=read('updated_ref_table.csv.gz')
    return dict(filed=read('filed_table.csv.gz'),matched=read('gated_49.csv.gz'),blend=d[d.policy=='blend'],shared=d[d.policy=='shared'])
def daily_paths():
    ref=contents('ref_paths')
    orig=read('baseline_audit.csv').query("scope=='all49'").set_index(['direction','phase','metric'])
    for k in MARKETS:
        base=contents('updated_'+k);more=contents('champs_'+k);prev=contents('selected_'+k);split=contents('split_'+k)
        assert np.array_equal(base['days'],ref[k+'_date']) and np.array_equal(base['days'],split['date'])
        for di in DIRS:
            if di[-1]!=k:continue
            for ph,sl in slices(int(base['year'])).items():
                data={key:expand(base,di,key) for key in ['main','fixed_energy','uniform','no_attention','no_update','no_feedback','instant','price','volume','random','rawlag','rawlag_only','raw20','background','no_context','fixed_energy_plain','raw60','raw120','raw240']}
                for name in ('index','EW','FJ'):data[name]=ref[di+'_'+name]
                for col in ('ar','sharpe'):
                    name=orig.loc[(di,ph,col),'path']
                    data['filed_'+col]=ref[name]
                    for key in ('blend','shared','matched'):
                        data[key+'_'+col]=(prev if key=='matched' else more)[f'{di}__{key}__{ph}__{col}']
                for key in ('flat','switch'):data[key]=prev[f'{di}__prior__{key}']
                data['plain']=frame(split[f'fixed_{k}__0__000'])
                data['flat_current']=expand(split,di,'112')
                data['simple_gate']=expand(split,di,'110')
                assert np.max(abs(expand(split,di,'111')-data['main']))<1e-8
                data={nm:frame(q)[sl] for nm,q in data.items()}
                yield k,di,ph,base['days'][sl],base['market'][sl],data
def long_table():
    new=read('updated_history.csv.gz').query("case=='main'").copy()
    old=read('history_res.csv.gz').query("policy=='native'").copy()
    old['period']=old.year.astype(str).replace({'0':'old'})
    p=read('from24_results.csv.gz').query("model in ['EW','index']").copy()
    p['period']=p.period.replace({'ext':'second'})
    keys=['pool','period'];cols=['ar','sr','total','mdd','beta']
    refs=pd.concat([p,old],ignore_index=True)
    refs['variant']=refs.model.replace({'equal_weight':'EW'})
    out=pd.concat([new,refs],ignore_index=True)
    return out.groupby(keys+['variant'],as_index=False)[cols].mean()
def first_order():
    y=read('final_counts.csv.gz')
    return y[y.method=='switch'].set_index(['ref','phase'])
def intervals():
    x=read('updated_intervals.csv.gz')
    for name,left,right in [('positive','lo_ar','lo_sr'),('del5','del5_ar','del5_sr'),('delQ','worst_q_ar','worst_q_sr'),('equalbeta','adj_ar','adj_sr'),('wins','da','ds')]:
        x[name]=((x[left]>0)&(x[right]>0)).astype(int)
    return x
