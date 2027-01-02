"""Replay within-universe forecasts only. No model or portfolio parameters are fitted."""
from pathlib import Path
import sys, hashlib, csv, gc, traceback
HERE=Path(__file__).resolve().parent
ATT=HERE.parents[1]
sys.path.insert(0,str(ATT))
from local_fit import env,SEEDS,torch,ROOT,flush,np,R,json
from backtest import inputs
from bridge import POOLS,REF,ops,sha,pd,stats,ar,sr,mdd
from allocate import MAP
from learnbase import split_wide
import os
# Optional research archive checks. New runs always produce digests.
HPC=Path(os.environ['WF_ARCHIVE']) if os.getenv('WF_ARCHIVE') else None
pre='research/strict_open_20261222/results/'
members,checks={},{}
if HPC:
    checks={q:h for h,q in (a.split('  ',1) for a in (HPC/'SHA256SUMS').read_text().splitlines() if a.strip())}
    assert sha(HPC/'members.csv')==checks['archives/members.csv']
    with open(HPC/'members.csv',newline='') as f:
        members={r['file']:r['sha256'] for r in csv.DictReader(f)}
canonical='MLP XGBoost LSTM Transformer PatchTST StockMixer HireVAE RSAP-DFM PRISM-VQ Kronos'.split()
classics={v:k for k,v in MAP.items() if k!='mv'}
def check(q,acc):
    path=REF/'results'/q
    h=sha(path)
    if HPC: assert h==members[pre+q],q
    acc[q]=h
    return path

@torch.no_grad()
def run(k,group):
    b,_,parts,_=env.market(k,'strict')
    p=b.p
    d=k+'_'+k
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    dates=p.d[b.days+1]
    phs=['year','ext']
    assert np.array_equal(np.concatenate([p.step(ph) for ph in phs]),b.days)
    assert all(np.array_equal(x.ids,p.ids[i]) and x.i==i for x,i in zip(b.obs,b.days))
    panel={}
    for fn in ['rows.npy','exposure.npy','tape.npz']:
        h=sha(p.p/fn)
        if HPC: assert h==checks['data/main/latest/panels/'+POOLS[k]+'/'+fn],fn
        panel[fn]=h
    print(k,group,'panel verified',len(dates))
    out=HERE/k
    out.mkdir(exist_ok=True)
    def account(name,seq,receipt,stock=None):
        if stock is None:
            assert len(seq) in [1,3]
            assert all(len(q)==len(dates) and all(len(v)==len(a.ids) and np.isfinite(v).all() for v,a in zip(q,b.obs)) for q in seq)
            mean=[ops.normalized(np.mean(x,axis=0)) for x in zip(*seq)]
            stock=b.flat(mean)*1e4
        assert np.isfinite(stock).all()
        signed,pm=env.allocation(b, env.corrected(c,b,stock,adj,env.SPEC),g)
        assert np.all(pm[:,1]==12.) and np.all(pm[:,0]==g['gate'])
        df=b.exact(signed,pm,fee=.0015)
        assert np.array_equal(dates,df.date.astype(str).to_numpy())
        assert df.kkt.max()<1e-8 and np.isfinite(df.net).all()
        err=float(np.max(abs(df.net.to_numpy()-b.fast(signed,pm)[:,0])))
        assert err<1e-7
        if name=='M2':
            tab=ATT.parents[2]/'accounts'/'Table1_daily_net.csv'
            ref=pd.read_csv(tab)
            ref=ref.loc[ref.pool==POOLS[k]]
            np.testing.assert_array_equal(ref.trade.to_numpy(), dates)
            np.testing.assert_allclose(df.net,ref.WaveletFusion,atol=1e-10,rtol=0.)
        row=dict(name=name,pool=POOLS[k],seeds=len(seq) if seq else 3,**stats(df),mirror_error=err,kkt=df.kkt.max())
        df[['date','net','gross','turnover','benchmark_tr','cost','kkt']].to_csv(out/(name+'.csv'),index=False)
        (out/(name+'.json')).write_text(json.dumps(dict(row=row,sources=receipt,panel=panel,signal=hashlib.sha256(stock.tobytes()).hexdigest()),default=lambda x:x.item(),indent=1))
        print(k,name,*(round(row[q],4) for q in ['ar','sharpe','mdd']))
    if group=='base':
        path=R/f'{k}_M2.npz'
        with np.load(path) as f:
            assert np.array_equal(f['trade'],dates) and np.array_equal(f['symbols'],p.t['symbol'])
            account('M2',[],{path.name:sha(path)},b.z(np.mean([f[str(s)] for s in SEEDS],axis=0)))
        for name in canonical+list(classics):
            receipt={}
            seq=[]
            if name in classics:
                with np.load(check('classical/'+d+'/'+classics[name]+'/coef.npz',receipt)) as z:
                    raw=[v[0]+p.x(i)@v[1:] for ph in phs for i,v in zip(p.step(ph),z[ph])]
                    seq.append([ops.normalized(x) for x in raw])
            else:
                sub='frozen_'+k if name=='Kronos' else d
                for sd in SEEDS:
                    raw=[]
                    for ph in phs:
                        path=check(f'learn/{name}/{sub}/{ph}_{sd}.npy',receipt)
                        raw.extend(split_wide(p,ph,np.load(path,allow_pickle=False)))
                    seq.append([ops.normalized(x) for x in raw])
            account(name,seq,receipt)
    else:
        raise ValueError("Use base for the within-universe comparison.")
    flush()
if __name__=='__main__':
    torch.set_num_threads(3)
    for k in sys.argv[2] if len(sys.argv)>2 else 'ABC':
        run(k,sys.argv[1] if len(sys.argv)>1 else 'base')
