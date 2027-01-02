"""Collect original account paths, verify every selected comparison before paired analysis."""
from bridge import *
import gzip, csv
D0=REF/'results'
def ledger():
    data={}
    for kind in ['closing','pure','modulation']:
        with gzip.open(RD/(kind+'_daily.csv.gz'),'rt',encoding='utf-8-sig') as stream:
            for line in stream:
                arm,m,d,sd,f,vals=line.rstrip().split(',',5)
                if 'factors101' not in m or f!='net':continue
                key=(arm,m,d[-1])
                assert key not in data and sd=='0'
                data[key]=np.fromstring(vals,sep=',')[:,None]
    return data
def lookup(d,arm,model,waves,table='closing_table'):
    k=d[-1]
    if model.startswith(('P-','Q-')):
        return waves[(arm,model,k)]
    if model in ('MarketBeta','EqualWeight'):
        with np.load(D0/'continuous/reference/EqualWeight'/f'{k}_{k}/0.npz') as f:
            return f['market' if model=='MarketBeta' else 'net'][:,None]
    if model=='RidgeMVTO':
        names=dict(feedback='calendar',text='content',common='reference')
        with np.load(D0/'continuous'/names[arm]/model/d/'0.npz') as f:
            return f['net'][:,None]
    if table=='term_table':
        cat='own' if model.startswith(('FJ-','T-')) else 'controls'
        folder=D0/'term'/(cat+'_'+k)/('local_'+k if model=='StockTrend' else d)/model
        assert folder.is_dir(),folder
        files=sorted(folder.glob(arm+'_*.npz'))
        assert len(files) in (1,3),(files,model,d)
        return np.stack([np.load(a)['a'][:,0] for a in files],-1)
    if model=='NoScore':arm='common'
    folder=D0/'duo/accounts'/('local_'+k if model in ('NoScore','StockTrend','Beta60') else d)/model
    files=sorted(folder.glob(arm+'_*.npz'))
    assert len(files) in (1,3),(folder,files,model,d)
    return np.stack([np.load(a)['net'] for a in files],-1)
def assemble():
    waves=ledger();ref=refset()
    larger=pd.read_csv(OUT/'archive_references.csv');larger=larger[larger.scope=='evening']
    proof=[];res={};names=[]
    for k in POOLS:
        p=Pool(k);days=dates(p,'full');n=len(p.step('year'))
        res[k+'_date']=p.d[days+1]
        for d in DIRS:
            if d[-1]!=k:continue
            for phase,sl in [('year',slice(n)),('full',slice(None)),('second',slice(n,None))]:
                for tag in ['text33','all49','evening']:
                    if tag=='evening':
                        if phase!='year':continue
                        row=larger[larger.direction==d].iloc[0]
                    else:row=ref[(ref.phase==phase)&(ref.ref==tag)&(ref.direction==d)].iloc[0]
                    for field in ['ar','sharpe']:
                        if tag=='evening':
                            m=row[field+'_name'];arm=row[field+'_arm'];table=row[field+'_table']
                        else:
                            name=row[field+'_name']
                            m,arm=name.split('@') if '@' in name else (name,'text')
                            table='closing_table'
                        vals=lookup(d,arm,m,waves,table)
                        assert len(vals)==len(days)
                        value=np.mean([(ar if field=='ar' else sr)(x[sl]) for x in vals.T])
                        diff=abs(value-row[field])
                        assert diff<1.e-7,(phase,tag,d,field,m,arm,value,row[field])
                        key=(table,arm,m,hashlib.sha256(vals.tobytes()).hexdigest())
                        if key not in names:
                            names.append(key);res['p'+str(len(names))]=vals
                        proof.append(dict(phase=phase,direction=d,scope=tag,metric=field,table=table,arm=arm,model=m,n=vals.shape[1],verified=value,diff=diff,path='p'+str(names.index(key)+1)))
            for name,model,arm in [('EW','EqualWeight','text'),('FJ','P-stock-rank-state','text'),('index','MarketBeta','text')]:
                if name=='FJ':
                    vectors=[]
                    with gzip.open(RD/'closing_daily.csv.gz','rt',encoding='utf-8-sig') as stream:
                        for line in stream:
                            if line.startswith(f'text,{model},{d},'):
                                _,_,_,s,metric,rr=line.rstrip().split(',',5)
                                if metric=='net':vectors.append((int(s),np.fromstring(rr,sep=',')))
                    assert len(vectors)==3
                    vals=np.stack([v for s,v in sorted(vectors)],-1)
                else:vals=lookup(d,arm,model,waves)
                res[d+'_'+name]=vals
        del p;gc.collect()
    table=pd.read_csv(RD/'closing_table.csv')
    for d in DIRS:
        n=251 if d[-1]=='C' else 242
        for name,model in [('EW','EqualWeight'),('index','MarketBeta'),('FJ','P-stock-rank-state')]:
            q=table[(table.arm=='text')&(table.direction==d)&(table.model==model)&(table.phase=='year')].iloc[0]
            vals=res[d+'_'+name][:n]
            assert abs(np.mean([ar(x) for x in vals.T])-q.ar)<1e-8
            assert abs(np.mean([sr(x) for x in vals.T])-q.sharpe)<1e-8
    write(proof,OUT/'baseline_audit.csv')
    save(VIZ/'ref_paths.npz',**res)
    log('checks',len(proof),'distinct',len(names),'max diff',max(a['diff'] for a in proof))
if __name__=='__main__':assemble()
