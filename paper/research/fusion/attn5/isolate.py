"""Pure model signals with the same optimizer and beta schedule.
For each score run a second diagnostic with the historical sign rule intact.
No feedback, momentum or contextual factors are applied in these two accounts.
"""
from local_fit import env, torch, np, ROOT, R, SEEDS, log, sha, flush
from bridge import write, stats, ar, pd, POOLS
from backtest import inputs
import sys
def run(k,models):
    b,_,parts,_=env.market(k,'strict')
    g=env.conditions(b)
    pm=b.param(g['gate'],12.)
    results=[]
    for model in models:
        name=R/f'{k}_{model}.npz'
        with np.load(name,allow_pickle=False) as f:
            for a,e in [('signal',b.p.d[b.days]),('trade',b.p.d[b.days+1]),('symbols',b.p.t['symbol'])]:
                np.testing.assert_array_equal(f[a],e)
            z=b.z(np.mean([f[str(sd)] for sd in SEEDS],axis=0))
        signed,pm0=env.allocation(b,z,g)
        np.testing.assert_array_equal(pm,pm0)
        for mode,x in [('direct',z),('switch',signed)]:
            df=b.exact(x,pm)
            assert df.kkt.max()<1.e-8
            r=stats(df)
            row=dict(pool=POOLS[k],model=model,mode=mode,**r,source=sha(name))
            results.append(row)
            write(df,R/f'pure_{k}_{model}_{mode}.csv')
            log(k,model,mode,'ar',round(r['ar'],5))
    write(results,R/f'pure_{k}.csv')

if __name__=='__main__':
    for k in 'ABC':
        run(k,sys.argv[1:] or ['M0','M1','M2','M3','M4'])
        flush()
