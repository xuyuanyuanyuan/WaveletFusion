"""Evaluate on the original WaveletFusion book. No model tuning or retraining here."""
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent
ATT=HERE.parents[1]
sys.path.insert(0,str(ATT))
from local_fit import env,torch,SEEDS,np,R,flush
from backtest import inputs,rankic
from bridge import stats,sha,pd,POOLS
from router import basis
from wavebank import prefix,rolling
def frozen(b):
    # Same normalizations, channels and 5-session lag. Lock both weights to a single width or band.
    p=b.p
    r=p.t['ret'].clip(-.3,.3)
    vol=np.sqrt(rolling(r*r,120)).clip(.005,.10)[b.days-5]
    z=prefix(np.log1p(r))
    t=b.days-4
    def pair(w):
        right=z[t]-z[t-w];left=z[t-w]-z[t-2*w];norm=np.sqrt(2*w)*vol
        return np.arcsinh((right+left)/norm),np.arcsinh((right-left)/norm)
    def score(a,d):return b.z(b.z(a*vol/.02,3.)+b.z(d,3.))
    for w in [5,30]:
        yield 'Haar'+str(w*2),score(*pair(w))
    a=np.zeros(b.shape+(16,));d=np.zeros_like(a)
    # Blocked for RAM.
    for lo in range(0,b.shape[1],40):
        hi=min(lo+40,b.shape[1]);ids=slice(lo,hi)
        end=t[:,None];h=np.arange(1,121)[None,:];x=z[:,ids]
        l=x[end-h]-x[end-2*h];rr=x[end]-x[end-h]
        scale=np.sqrt(2*h)[...,None]*vol[:,None,ids]
        for arr,out in [(rr+l,a),(rr-l,d)]:
            out[:,ids,:]=np.arcsinh(arr/scale).transpose(0,2,1)@basis().T
    for i in range(16):yield 'Band%02d'%(i+1),score(a[...,i],d[...,i])
    yield 'ReconstructedUniform',score(a.mean(2),d.mean(2))
def run(k,mode):
    b,_,parts,_=env.market(k,'strict')
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    out=HERE/'accounts'/k;out.mkdir(parents=True,exist_ok=True)
    raw=HERE/'results'
    hashes=json.loads((HERE.parent/'baseline_replay'/k/'M2.json').read_text())['panel']
    assert all(sha(b.p.p/f)==h for f,h in hashes.items())
    labels=b.p.labels(5)[b.days]
    def check(net,tag):
        signed,pm=env.allocation(b,env.corrected(c,b,net,adj,env.SPEC),g)
        assert np.all(pm[:,1]==12.) and np.all(pm[:,0]==g['gate'])
        df=b.exact(signed,pm,fee=.0015)
        assert np.array_equal(df.date.astype(str),b.p.d[b.days+1])
        err=np.max(np.abs(df.net.to_numpy()-b.fast(signed,pm)[:,0]))
        assert err<1e-7 and df.kkt.max()<1e-8
        if tag=='WaveletFusion':
            np.testing.assert_allclose(df.net,pd.read_csv(HERE.parent/'baseline_replay'/k/'M2.csv').net,atol=1e-10,rtol=0.)
        df['rankic5']=rankic(net,b.v,labels)
        row=dict(model=tag,pool=POOLS[k],**stats(df),rankic5=df.rankic5.mean(),mirror_err=err)
        df[['date','net','gross','turnover','benchmark_tr','cost','kkt','rankic5']].to_csv(out/(tag+'.csv'),index=False)
        (out/(tag+'.json')).write_text(json.dumps(row,default=lambda q:q.item(),indent=1))
        print(k,tag,*(round(row[a],5) for a in ['ar','sharpe','mdd','rankic5']),flush=True)
    for tag in (['WaveletFusion'] if mode=='base' else ['WaveDSTN','MultiWave','TimeMixer']):
        path=R/f'{k}_M2.npz' if tag=='WaveletFusion' else raw/f'{k}_{tag}.npz'
        with np.load(path) as f:
            assert np.array_equal(f['trade'],b.p.d[b.days+1]) and np.array_equal(f['symbols'],b.p.t['symbol'])
            if tag!='WaveletFusion':
                meta=json.loads(path.with_suffix('.json').read_text())
                assert meta['sha']==sha(path) and meta['inputs']['tape']==hashes['tape.npz']
                assert np.array_equal(f['cutoff'],b.p.d[b.days-5])
                for s,inf in zip(SEEDS,meta['info']):
                    assert inf['pool']==k and inf['seed']==s and inf['model']==tag and len(inf['loss'])==4
                    assert all(sha(HERE/name)==h for name,h in inf['code'].items())
            x=[f[str(s)] for s in SEEDS]
            assert all(np.isfinite(a).all() and not a[~b.v].any() for a in x)
            check(b.z(np.mean(x,axis=0)),tag)
    if mode=='base':
        for tag,x in frozen(b):check(x,tag)
if __name__=='__main__':
    torch.set_num_threads(2)
    for k in sys.argv[2] if len(sys.argv)>2 else 'ABC':run(k,sys.argv[1]);flush()
