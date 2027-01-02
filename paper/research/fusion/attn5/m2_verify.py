"""Independent recomputation using NumPy and the recorded per-day net returns."""
from pathlib import Path
import hashlib,json,csv,sys
import numpy as np
D=Path(__file__).resolve().parent
P=D/'m2'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(records,file):
    with (P/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(records[0]))
        w.writeheader()
        w.writerows(records)
def doc(f):
    return json.loads(f.read_text('utf8'))
def annual(ret):
    return (np.prod(1.+ret)**(252/len(ret))-1.)*100.
def verify_fit():
    fits=[]
    for k in 'ABC':
        for file in sorted(P.glob(f'{k}_*_*.json')):
            j=doc(file)
            if 'epochs' not in j:continue
            assert j['pool']==k and j['exit']=='2025-06-27' and j['last']=='2025-05-28'
            assert j['train_days']==(418 if k=='C' else 399) and j['seed'] in [17,29,43]
            assert len(j['epochs'])==4 and np.isfinite(j['epochs']).all()
            assert j['source']==sha(D/'m2_fit.py')
            h=hashlib.sha256()
            with np.load(file.with_suffix('.npz')) as a:
                for name in a.files:
                    h.update(name.encode());h.update(a[name].tobytes())
            assert h.hexdigest()==j['hash']
            m=j['case']
            if m=='check':
                assert j['hash']==doc(D/'fits'/f'{k}_M2_17.json')['hash']
            assert not j['grad']['cross.weight'] and not j['delta']['cross.weight']
            def off(name,disabled):
                assert (j['grad'][name]==0)==disabled and (j['delta'][name]==0)==disabled,(m,name)
            off('order',m in ('fixed75','no_mem'))
            off('aux.weight',m=='no_aux')
            for t in ['q','k','v']:
                off(f'a_from_d.{t}.weight',m in ['no_DtoA','no_A','no_D'])
                off(f'd_from_a.{t}.weight',m in ['no_AtoD','no_A','no_D'])
            fits.append({key:j[key] for key in ('pool','case','seed','train_days','exit','alpha','hash')})
    assert len(fits)==102
    assert sum(f['case']=='check' for f in fits)==3
    dump(fits,'training.csv')
    print('verified 99 ablation fits and 3 exact checks')
def target_checks():
    fits=[]
    lines=[]
    for k in 'ABC':
        rows=read(P/f'{k}_targets.csv')
        assert len(rows)==3
        with np.load(P/f'{k}_targets.npz') as z:
            assert z['trade'].tolist()==[x['date'] for x in read(D/'results'/f'daily_{k}_M2.csv')]
            for row in rows:
                m=row['case']
                assert abs(annual(z[m])-float(row['annual']))<1e-7
                for sd in [17,29,43]:
                    path=P/f'{k}_{m}_{sd}.npz'
                    info=doc(path.with_suffix('.json'))
                    assert info['code']==sha(D/'m2_targets.py') and info['exit']=='2025-06-27'
                    assert info['pool']==k and info['seed']==sd and info['control']==m
                    assert len(info['losses'])==4 and np.isfinite(info['losses']).all()
                    assert (info['response_grad'][0]==0)==(m=='without5')
                    assert (info['response_grad'][1]==0)==(m=='without20')
                    hh=hashlib.sha256()
                    with np.load(path) as u:
                        for name in u.files:
                            hh.update(name.encode());hh.update(u[name].tobytes())
                    assert hh.hexdigest()==info['hash']
                    fits.append({key:info[key] for key in ('pool','control','seed','train_days','exit','alpha','hash','response_grad')})
                lines.append(row)
    assert len(fits)==27
    dump(fits,'training_targets.csv')
    dump(lines,'targets.csv')
    print('27 target and encoder controls verified')
def verify_all():
    summed=[];shap=[];attn=[];daily=[];tab=[]
    for k in 'ABC':
        data=read(P/f'{k}_all.csv')
        assert len(set(x['case'] for x in data))==len(data)
        info=read(D/'results'/f'daily_{k}_M2.csv')
        length=369 if k=='C' else 357
        assert len(info)==length
        with np.load(P/f'{k}_all.npz') as a:
            assert a['trade'].tolist()==[q['date'] for q in info]
            assert len(a.files)==len(data)+1
            full=annual(a['M2'])
            np.testing.assert_allclose(a['M2'],[float(q['net']) for q in info],atol=1e-8,rtol=1e-8)
            for row in data:
                r=a[row['case']]
                assert r.shape==(length,) and np.isfinite(r).all()
                x=annual(r)
                assert abs(x-float(row['annual']))<1.e-7
                assert abs(full-x-float(row['full_minus_case']))<1.e-7
                if row['exact_daily_max']:assert float(row['exact_daily_max'])<1.e-7
                summed.append(row)
            arr={w:a[w] for w in a.files if w!='trade'}
            for j,day in enumerate(a['trade']):
                daily.append(dict(pool=data[0]['pool'],day=day,**{w:t[j] for w,t in arr.items()}))
        ak=read(P/f'{k}_coalitions.csv')
        with np.load(P/f'{k}_coalitions.npz') as a:
            assert a['trade'].tolist()==[q['date'] for q in info]
            assert len(ak)==128 and len(a.files)==129
            for row in ak:
                assert abs(annual(a['mask'+row['mask']])-float(row['annual']))<1e-7
        phi=read(P/f'{k}_shapley.csv')
        assert len(phi)==7
        assert abs(sum(float(q['average_gain_pp']) for q in phi)+float(phi[0]['base'])-full)<1e-7
        tab.extend(ak)
        shap.extend(phi)
        trace=doc(P/f'{k}_trace.json')
        stats=trace['stats']
        ex=trace['example']
        for branch in range(2):
            s=[t for t in stats if t['branch']==branch]
            assert len(s)==3
            assert all(np.isclose(sum(t['distribution']),t['count']) for t in s)
            num=sum(t['count'] for t in s)
            ag={f:sum(t[f] for t in s)/3 for f in ['alpha','memory20','mean_age']}
            ag.update({f:sum(t[f] for t in s)/num for f in ['peak','recent5','effective','age','lag']})
            path=ex['paths'][branch]
            assert abs(sum(path['time'])-1)<1e-5 and abs(sum(path['weights'])-1)<1e-5
            score=2*np.array(ex['energy'])+.5*(np.array(path['local'])+np.array(path['correction']))
            w=np.exp(score-score.max());w/=w.sum()
            np.testing.assert_allclose(w,path['weights'],atol=2e-6)
            assert abs(np.dot(w,path['raw'])-path['weighted'])<1e-5
            attn.append(dict(pool=data[0]['pool'],readout='A' if branch==0 else 'D',stock_days=num//3,**ag))
        print(k,'reference',round(full,5),'base',phi[0]['base'],'rows',len(data),'max daily difference',max(float(q['exact_daily_max'] or 0) for q in data))
    dump(summed,'accounts.csv')
    dump(attn,'attention.csv')
    dump(shap,'shapley.csv')
    dump(tab,'coalitions.csv')
    dump(daily,'daily.csv')
    print('verified',len(summed),'matched accounts,',len(tab),'coalitions',len(daily),'dates')
if __name__=='__main__':
    verify_fit()
    if 'fits' not in sys.argv:
        verify_all()
        target_checks()
