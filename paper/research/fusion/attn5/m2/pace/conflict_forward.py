"""Exploratory future cross-sectional ranking on the common-sample 10-day and 60-day disagreement set."""
from test_paths import H,MK,write,rows
import numpy as np
from scipy.stats import rankdata,spearmanr
def run(k):
    pool=MK[k]
    with np.load(H/f'{k}_probe.npz') as data:
        mask=data['mask']
        assert int(mask.sum())==int(next(x for x in rows(H/'hidden.csv') if x['pool']==pool and x['window']=='conflict')['n'])
    with np.load(H/f'{k}_frozen.npz') as f:
        y={h:f['future'+str(h)] for h in [5,20]}
        labels=['M1','M2','no_D','Aonly','fusedD','Donly20','uniformD','final_M2','final_no_D','final_Aonly']
        m={key:f[key] for key in labels}
        dates=f['signal']
    summary=[];data=[]
    with np.load(H/f'{k}_ridge.npz') as f:
        for h in [5,20]:
            bench={key:f[key+str(h)] for key in ['multi','A','D','AD']}
            scores={**m,**bench}
            valid=mask & np.isfinite(y[h])
            assert all(np.isfinite(x[valid]).all() for x in scores.values())
            for i in np.flatnonzero(valid.sum(1)>=10):
                idx=valid[i]
                vec=np.vstack([y[h][i,idx]]+[v[i,idx] for v in scores.values()])
                z=rankdata(vec,axis=1)
                if (z.std(1)==0).any():continue
                r=np.corrcoef(z)[0,1:]
                if i%50==0:
                    np.testing.assert_allclose(r,[spearmanr(vec[0],p).statistic for p in vec[1:]],atol=1e-9)
                data.append(dict(pool=pool,h=h,date=dates[i],n=int(idx.sum()),**dict(zip(scores,r))))
            for minimum in [10,20]:
                sub=[d for d in data if d['h']==h and d['n']>=minimum]
                summary.append(dict(pool=pool,h=h,minimum=minimum,days=len(sub),observations=sum(q['n'] for q in sub),
                                    **{key:np.mean([q[key] for q in sub]) for key in scores}))
    return summary,data
if __name__=='__main__':
    a=[];b=[]
    for k in MK:
        s,t=run(k);a+=s;b+=t
        for r in s:print(k,r['h'],r['minimum'],r['days'],' '.join(f'{key} {r[key]:.5f}' for key in ['M2','no_D','Aonly','multi','D','final_M2','final_no_D']))
    write('conflict_rank.csv',a)
    write('conflict_rank_daily.csv',b)
