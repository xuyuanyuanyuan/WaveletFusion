"""Exploratory change-of-speed test. Same stock 5 sessions apart. No re-fitting or threshold selection."""
from test_paths import H,MK,P,write,rows,setup,band_data,pref,sha
import json,numpy as np
def run(k):
    pool=MK[k]
    path=P/pool/'tape.npz'
    assert sha(path)==json.loads((H/f'{k}_source.json').read_text('utf8'))['tape']
    with np.load(path) as f:t={n:f[n] for n in ['ret','valid','live','date','symbol']}
    with np.load(H/f'{k}_frozen.npz') as f:days=f['test'];basis=f['basis'];tick=f['tick']
    with np.load(H/f'{k}_probe.npz') as f:data=dict(f)
    assert np.all(np.diff(days)==1)
    x,c=setup(t,days);v=x[20]
    ok=t['valid'][days-5]
    w=x[10];q=x[60]
    conflict=ok&w['ok']&q['ok']&(w['sign']==q['sign'])&(w['pace']!=q['pace'])
    assert np.array_equal(conflict,data['mask'])
    # Recheck joint directions on the common observations using only saved scores and slopes.
    for r in rows(H/'hidden.csv'):
        if r['pool']!=pool or not r['window'].startswith('conflict'):continue
        m=conflict.copy()
        if r['window']!='conflict':m&=(w['sign']==(1 if r['window'].endswith('up') else -1))
        assert m.sum()==int(r['n'])
        for key in ['D','A','wD','plain','M0','pooled','multi']:
            good=(data['10_'+key][m]*w['delta'][m]>0)&(data['60_'+key][m]*q['delta'][m]>0)
            assert abs(good.mean()*100-float(r[key]))<1e-8
    valid=ok&v['ok']
    g=5
    assert g==5
    both=valid[g:]&valid[:-g]&(v['sign'][g:]==v['sign'][:-g])
    # Require a persistent total direction even on the four intermediate days.
    for i in range(1,g):
        both &= (v['sign'][i:i-g]==v['sign'][g:]) & ok[i:i-g] & t['valid'][days[i:i-g]]
    old=np.sign(v['delta'][:-g]);new=np.sign(v['delta'][g:])
    scores={key:data['20_'+key] for key in ['M0','multi','A','plain','D','wD','pooled']}
    scores['simple']=v['simple']
    scores['band']=band_data(t,days,basis)['D'][:,:,int(tick[1])]
    out=[]
    for s in [0,1,-1]:
        m=both&(v['sign'][g:]==s) if s else both
        for change in ['accelerate','slow','change','hold','all','missed_stability']:
            active=m.copy()
            if change in ['accelerate','slow','change']:active&=(old!=new)
            if change=='accelerate':active&=(v['pace'][g:]==1)
            if change=='slow':active&=(v['pace'][g:]==-1)
            if change in ['hold','missed_stability']:active&=(old==new)
            row=dict(pool=pool,window=20,step=g,direction=['all','up','down'][s],group=change,n=int(active.sum()),
                  dates=int(active.any(1).sum()),symbols=int(active.any(0).sum()))
            for name,p in scores.items():
                p0=np.sign(p[:-g]);p1=np.sign(p[g:])
                hit=(p0==old)&(p1==new)
                if change=='missed_stability':hit=p0!=p1
                row[name]=100*hit[active].mean()
            out.append(row)
    return out
if __name__=='__main__':
    out=[]
    for k in 'ABC':
        y=run(k)
        print(k,[(r['group'],r['n'],*[round(r[key],2) for key in ['M0','multi','plain','D','wD','pooled','simple','band']]) for r in y[:6]],flush=True)
        out+=y
    write('dynamics.csv',out)
