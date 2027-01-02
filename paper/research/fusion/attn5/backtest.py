"""Same one-account, next-open execution in all pools and model runs."""
from local_fit import env, torch, np, ROOT, R, F, SEEDS, dump, sha, log, save, flush, json
from bridge import write, stats, ar, pd, REF, POOLS
from scipy.stats import rankdata
import sys
def rankic(x,valid,y):
    ok=valid & np.isfinite(y)
    r=[]
    for i in range(len(x)):
        if ok[i].sum() < 60:
            r.append(np.nan)
            continue
        a,b=rankdata(x[i,ok[i]]),rankdata(y[i,ok[i]])
        r.append(np.corrcoef(a,b)[0,1])
    return np.array(r)

def inputs(k,b,parts):
    path=R/f'common_{k}.npz'
    hashes={str(f.name):sha(f) for f in [ROOT/'gate_live.py',ROOT/'books.py',ROOT/'update_model.py',
            ROOT/'speed_run.py',ROOT/'external_run.py',ROOT/'feedback.py',ROOT/'router.py',REF/'vendor/engine.py',
            REF/'duo_audit.py',b.p.p/'tape.npz',b.p.p/'rows.npy']}
    if not path.exists():
        log(k,'computing lagged common inputs')
        c=env.context_new(b.p,b)
        t=env.lightweight(b.p,b)
        channels,_=env.components_now(b,t,env.SPEC)
        adj=env.pair_z(b,channels,env.SPEC['ratio'])
        del channels,t
        save(path,**c,adj=adj,days=b.p.d[b.days])
        dump(dict(files=hashes,cache=sha(path)),path.with_suffix('.json'))
        flush()
    assert json.loads(path.with_suffix('.json').read_text('utf8'))==dict(files=hashes,cache=sha(path))
    with np.load(path) as f:
        c=dict(f)
    assert np.array_equal(c.pop('days'),b.p.d[b.days])
    return c,c.pop('adj')

@torch.no_grad()
def run(k,modes):
    b,_,parts,_=env.market(k,'strict')
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    ref=None
    if (ROOT/'report_3pool'/f'modules_{k}.npz').exists():
        with np.load(ROOT/'report_3pool'/f'modules_{k}.npz') as f:
            ref=f['local']
            assert np.array_equal(g['gate'],f['gate']) and np.array_equal(f['days'],b.p.d[b.days+1])
    y={h:b.p.labels(h)[b.days] for h in (1,5,20)}
    for mode in modes:
        path=R/f'{k}_{mode}.npz'
        with np.load(path,allow_pickle=False) as f:
            for a,e in [('signal',b.p.d[b.days]),('trade',b.p.d[b.days+1]),('symbols',b.p.t['symbol'])]:
                np.testing.assert_array_equal(f[a],e)
            for prefix in (['','locked'] if mode=='M1' else [''] if mode=='M0' else ['','off']):
                tag=mode+prefix
                zv=[f[prefix+str(s)] for s in SEEDS]
                assert all(np.isfinite(a).all() and (a[~b.v]==0).all() for a in zv)
                stock=b.z(np.mean(zv,axis=0))
                metrics=[]
                for sd,x in zip([0]+list(SEEDS),[stock]+zv):
                    if sd and prefix:continue
                    z=env.corrected(c,b,x,adj,env.SPEC)
                    signed,pm=env.allocation(b,z,g)
                    assert np.all(pm[:,1]==12.) and np.all(pm[:,0]==g['gate'])
                    if sd:
                        # Per-seed robustness. Verify the compiled mirror below before using it.
                        r=b.fast(signed,pm)[:,0]
                        metrics.append(dict(pool=POOLS[k],model=tag,seed=sd,ar=ar(r)))
                        continue
                    df=b.exact(signed,pm,fee=.0015)
                    assert df.kkt.max()<1.e-8 and np.isfinite(df.net).all()
                    err=float(np.max(abs(df.net.to_numpy()-b.fast(signed,pm)[:,0])))
                    assert err<1.e-7
                    row=dict(pool=POOLS[k],model=tag,seed=0,**stats(df),kkt=df.kkt.max(),
                             mirror_error=err,vs_report=ar(df.net)-ar(ref) if ref is not None else None,report_ar=ar(ref) if ref is not None else None,
                             max_daily_vs_report=max(abs(df.net.to_numpy()-ref)) if ref is not None else None,source=sha(path))
                    df['gate']=g['gate']
                    for h,t in y.items():
                        for name,scores in [('raw',stock),('signed',signed)]:
                            nm=name+'_ic'+str(h)
                            df[nm]=rankic(scores,b.v,t)
                            row[nm]=df[nm].mean()
                    log(k,tag,'AR',round(row['ar'],5),'delta',row['vs_report'],'max daily',row['max_daily_vs_report'])
                    write(df,R/f'daily_{k}_{tag}.csv')
                    metrics.append(row)
                write(metrics,R/f'metrics_{k}_{tag}.csv')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('modes',nargs='+')
    parser.add_argument('--pools',default='ABC')
    args=parser.parse_args()
    torch.set_num_threads(4)
    for k in args.pools:
        run(k,args.modes)
        flush()
