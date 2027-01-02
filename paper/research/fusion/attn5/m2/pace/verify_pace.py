"""Independent recheck on archived pair files, tape and saved scores. No network or market engine imports."""
import numpy as np
from pathlib import Path
import json,csv,hashlib,itertools,gzip,collections
H=Path(__file__).resolve().parent
import os
P=Path(os.environ.get('NIGHT_ROOT',next(q for q in Path(__file__).resolve().parents if q.name=='research')/'inputs'))/'main/latest/panels'
def read(s):
    with (H/(s+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def assert_equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def hit(a):return np.where(abs(a)<=1e-11,.5,a>0).mean()*100
def audit(k,pool,records):
    meta=json.loads((H/f'{k}_source.json').read_text(encoding='utf8'))
    assert sha(H/'extract.py')==meta['source'] and sha(H/f'{k}_frozen.npz')==meta['frozen']
    assert sha(P/pool/'tape.npz')==meta['tape']
    with np.load(P/pool/'tape.npz') as f:t={key:f[key] for key in ['date','symbol','ret','valid','live','intraday','overnight','cashadj','industry']}
    with np.load(H/f'{k}_frozen.npz') as f:z=dict(f)
    day={v:i for i,v in enumerate(t['date'])}
    symbol={v:i for i,v in enumerate(t['symbol'])}
    assert np.all(t['date'][z['test']+1]==z['trade']) and z['trade'][0]=='2025-07-01' and z['trade'][-1]=='2026-12-16'
    hist={(r['days'],r['direction']):r for r in read('identification') if r['pool']==pool and r['match']=='primary'}
    fut={(r['window'],r['direction'],r['horizon']):r for r in read('future') if r['pool']==pool and r['match']=='primary'}
    out={}
    for window,g in itertools.groupby(records,key=lambda x:x['window']):
        rows=list(g)
        h=int(window);d=h//2
        j=np.array([day[x['signal']] for x in rows])
        idx=np.searchsorted(z['test'],j)
        assert (z['test'][idx]==j).all()
        e=j-5
        assert (t['date'][e]==np.array([x['end'] for x in rows])).all()
        a,b=[np.array([symbol[x[key]] for x in rows]) for key in ['faster','slower']]
        sg=np.array([int(x['direction']) for x in rows])
        assert len(np.unique(np.r_[j,j]*len(symbol)+np.r_[a,b]))==2*len(j)
        def col(name):return np.array([float(x[name]) for x in rows])
        for label,ix,way in [('a',a,1),('b',b,-1)]:
            assert t['valid'][j,ix].all()
            # Audit each segment with independent matrix fits using the raw 120-day tape.
            lag=e[:,None]+np.arange(-119,1)
            r=t['ret'][lag,ix[:,None]].astype(float)
            assert np.all(t['live'][lag[:,-h:],ix[:,None]])
            assert_equal(np.sqrt(np.mean(r*r,axis=1)),col(label+'_vol'))
            curve=np.pad(np.cumsum(np.log1p(r[:,-h:]),axis=1),((0,0),(1,0)))
            assert_equal(curve[:,-1],col(label+'_total'))
            assert (np.sign(curve[:,-1])==sg).all()
            X=np.stack([np.ones(d+1),np.arange(d+1)],axis=1)
            first,last=[(np.linalg.pinv(X)@v.T)[1] for v in [curve[:,:d+1],curve[:,d:]]]
            assert_equal(first,col(label+'_old'));assert_equal(last,col(label+'_new'))
            assert np.all(sg*first>0) and np.all(sg*last>0) and np.all(way*(abs(last)-abs(first))>0)
        assert max(abs(col('a_total')-col('b_total')))<=.0025
        ratios=col('a_vol')/col('b_vol')
        assert max(ratios.max(),1/ratios.min())<=1.20
        for field in ['M2','M1','no_D','final_M2','final_no_D','future5','future20']:
            # The CSV writes shortest roundtrip decimals in each column's native dtype.
            assert_equal(col(field).astype(z[field].dtype),z[field][idx,a]-z[field][idx,b])
        # Independent open-to-open accumulation with dividend cash in nominal units.
        for horizon in [5,20]:
            for ix in [a,b]:
                future=z['future'+str(horizon)][idx,ix]
                mask=j+1+horizon<len(t['date'])
                dates=j[mask,None]+np.arange(1,horizon+2)
                ids=ix[mask,None]
                fees=t['cashadj'][dates[:,1:],ids]
                close=t['intraday'][dates[:,:-1],ids]
                over=t['overnight'][dates[:,1:],ids]
                units=np.cumprod(np.column_stack((np.ones(len(dates)),(close*over)[:,:-1])),axis=1)*close
                y=units[:,-1]*over[:,-1]+(units*fees).sum(1)-1.
                use=np.isfinite(future[mask])
                np.testing.assert_allclose(future[mask][use],y[use],atol=2e-6,rtol=1e-6)
                assert np.isnan(future[~mask]).all()
        for direction,mask in [('all',sg!=0),('up',sg==1),('down',sg==-1)]:
            e1=hist[window,direction]
            assert int(e1['pairs'])==mask.sum() and int(e1['dates'])==len(np.unique(j[mask]))
            for method in ['D_band','M2','M1','no_D','total','simple_same','ridge_multi','ridge_A','ridge_D','ridge_AD']:
                assert_equal(hit((col(method)*sg)[mask]),float(e1[method]))
            for future in ['5','20']:
                e2=fut[window,direction,future]
                dx=col('future'+future)
                sub=mask & np.isfinite(dx)&(abs(dx)>1e-11)
                assert int(e2['pairs'])==sub.sum()
                for method in ['M2','M1','final_M2','no_D','final_no_D','total','simple20','D_band']:
                    assert_equal(hit((col(method)*np.sign(dx))[sub]),float(e2[method]))
        out[window]=dict(pairs=len(j),max_gap_bp=round(float(max(abs(col('a_total')-col('b_total')))*10000),6),
            max_vol_ratio=round(float(max(ratios.max(),1/ratios.min())),6))
    return out
if __name__=='__main__':
    # Validate signed changes with matched total both above and below zero.
    for a,b in [(.02,.06),(-.02,-.06)]:
        first=np.repeat(a/5,5);last=np.repeat(b/5,5)
        for x,y,way in [(first,last,1),(last,first,-1)]:
            q=np.r_[x,y]
            assert_equal(q.sum(),a+b)
            assert_equal(2*q[-5:].sum()-q.sum(),way*(b-a))
            assert np.sign((y.mean()-x.mean())*q.mean())==way
    data={}
    with gzip.open(H/'pairs.csv.gz','rt',encoding='utf-8',newline='') as f:
        for pool,g in itertools.groupby(csv.DictReader(f),key=lambda x:x['pool']):
            k={'CSI300':'A','CSI500':'B','SP500':'C'}[pool]
            data[pool]=audit(k,pool,g)
            print('checked',pool,data[pool],flush=True)
    assert len(data)==3 and sum(v['20']['pairs'] for v in data.values())==32364
    (H/'audit.json').write_text(json.dumps(dict(checked=data,files={x.name:sha(x) for x in [H/n for n in ['extract.py','test_paths.py','pairs.csv.gz','identification.csv','future.csv','conflict.csv','accounts.csv','rankic.csv']]}),indent=2),'utf8')
