"""Daily paired inference at fixed choices. All confidence bands are conditional, with selection uncorrected."""
from robust import *
from baseline_paths import lookup
from functools import lru_cache
from datetime import datetime
BLOCKS=[5,20,60]
BOOT=4999
def table(a):
    return pd.read_csv(OUT/a)
def archive_envelope():
    pages=['closing_table','term_table','pure_table','modulation_table','evening','duo_table','retune_table']
    group=[]
    for key in pages:
        a=pd.read_csv(RD/(key+'.csv'))
        a=a[a.direction.isin(DIRS)].copy()
        a['report']=key
        a['condition']=a['arm'] if 'arm' in a else a['rule'] if 'rule' in a else key
        group.append(a[['phase','direction','model','ar','sharpe','beta','report','condition']])
    x=pd.concat(group,ignore_index=True)
    results=[]
    for (di,ph),q in x.groupby(['direction','phase']):
        z=dict(direction=di,phase=ph,rows=len(q),tables=q.report.nunique())
        for stat in ['ar','sharpe']:
            row=q.loc[q[stat].idxmax()]
            z.update({stat:row[stat],stat+'_name':row.model,stat+'_table':row.report,stat+'_arm':row.condition,stat+'_beta':row.beta})
        results.append(z)
    d=pd.DataFrame(results)
    prev=table('archive_references.csv')
    old=prev[prev.scope=='evening'].set_index('direction').sort_index()
    new=d[d.phase=='year'].set_index('direction').sort_index()
    assert np.max(abs(new[['ar','sharpe']]-old[['ar','sharpe']]).values)<1.e-7
    write(d,OUT/'evening_max.csv')
    return d
def rows_main():
    df=[]
    for name in ['primary','gated','higher']:
        t=table(name+'_metrics.csv.gz')
        x=t[t.model=='main'].copy()
        x['version']=name
        df.append(x)
    a=pd.concat(df,ignore_index=True)
    assert a.groupby(['policy','phase','direction']).size().eq(3).all()
    return a
def scorecard():
    old=archive_envelope()
    prev=table('archive_references.csv')
    archive=prev[prev.scope=='all_archives'].copy();archive['phase']='year'
    paper=table('references.csv');raw=rows_main()
    control=pd.concat([table(x+'_refs.csv.gz') for x in ('final','gated','higher')],ignore_index=True)
    match=['ar','sr','mdd','beta','total','alpha','to','vol','cost']
    cases=raw.groupby(['policy','phase','direction','pool'],as_index=False)[match].mean()
    group=[]
    base=pd.read_csv(RD/'closing_table.csv')
    je=base[(base.arm=='text')&(base.model=='P-stock-rank-state')].copy()
    for pol,x in cases.groupby('policy'):
        if pol not in ['original','unit','flat','tilt','tight','switch','onlybeta','onlysign','counter','off','gtilt','higher','risk2','highflat']: continue
        def vs(name,ref):
            right=ref[['direction','phase','ar','sharpe']].rename(columns={'ar':'refar','sharpe':'refsr'})
            d=x.merge(right,on=['direction','phase'],validate='1:1')
            assert len(d) in (11,33)
            d['ref']=name
            d['da']=d.ar-d.refar;d['ds']=d.sr-d.refsr
            d['ahead_ar']=(d.da>0).astype(int);d['ahead_sr']=(d.ds>0).astype(int)
            d['win']=((d.da>0)&(d.ds>0)).astype(int)
            d['strong']=((d.da>=5)&(d.ds>=.5)).astype(int)
            d['strong10']=((d.da>=10)&(d.ds>=.5)).astype(int)
            group.append(d)
        for tag in ['text20','text33','plain33','all49']:vs('filed_'+tag,paper[paper.ref==tag])
        for tag in ['text33','all49']:vs('matched_'+tag,control[(control.ref==tag)&(control.policy==pol)])
        vs('evening',old)
        vs('all_archives',archive)
        vs('jepa',je)
        big=control[control.ref=='all49'].groupby(['phase','direction'],as_index=False)[['ar','sharpe']].max()
        vs('best_across_policies',big)
    z=pd.concat(group,ignore_index=True)
    small=z.groupby(['policy','ref','phase'],as_index=False).agg(n=('win','size'),ahead_ar=('ahead_ar','sum'),ahead_sr=('ahead_sr','sum'),
        wins=('win','sum'),strong=('strong','sum'),strong10=('strong10','sum'),worst_AR=('da','min'),worst_SR=('ds','min'))
    write(small,OUT/'wins.csv')
    write(z[z.policy.isin(['switch','flat','original','higher'])],OUT/'direction_wins.csv.gz')
    write(cases,OUT/'strategy.csv.gz')
    z=small[(small.policy.isin(['flat','original','switch','higher','onlybeta']))&small.ref.isin(['filed_text33','filed_all49','matched_all49','evening','all_archives','best_across_policies'])]
    print(z.pivot(index=['policy','ref'],columns='phase',values=['wins','strong']).to_string(),flush=True)
def means(x):
    x=np.asarray(x)
    if x.ndim==1:x=x[:,None]
    a=100*np.expm1(np.log1p(x).mean(0)*252)
    s=x.mean(0)*np.sqrt(252.)/x.std(0,ddof=1)
    return a.mean(),s.mean()
def samples(n,h,draw):
    rng=np.random.default_rng(102924+37*n+h)
    first=rng.integers(0,n,size=(draw,(n+h-1)//h))
    # Circular moving blocks, common days across seeds and algorithms.
    idx=(first[:,:,None]+np.arange(h)[None,None,:]).reshape(draw,-1)[:,:n]%n
    w=np.zeros((draw,n),dtype='f8')
    np.add.at(w,(np.arange(draw)[:,None],idx),1.)
    return w
def bootweights(w,x):
    n=w.shape[1]
    u=w@x/n;m2=w@(x*x)
    vol=np.sqrt(((m2-n*u*u)/(n-1)).clip(1.e-16))
    a=100*np.expm1(w@np.log1p(x)*(252./n))
    return a,u*np.sqrt(252.)/vol
def block_test(data,h,draw=BOOT):
    x=np.column_stack(list(data.values()))
    n=x.shape[0];w=samples(n,h,draw);a,s=bootweights(w,x)
    ans={};i=0
    for name,u in data.items():
        end=i+(1 if u.ndim==1 else u.shape[1])
        ans[name]=np.column_stack([a[:,i:end].mean(1),s[:,i:end].mean(1)])
        i=end
    return ans
def interval(d):
    q=np.quantile(d,[.025,.975],axis=0)
    return dict(lo_ar=q[0,0],hi_ar=q[1,0],lo_sr=q[0,1],hi_sr=q[1,1],p_joint=(d.min(1)>0).mean())
def portfolio_beta(x,m):
    if x.ndim==1:x=x[:,None]
    return (m-m.mean())@x/np.sum((m-m.mean())**2)
def neutral(x,m):
    if x.ndim==1:x=x[:,None]
    return x-(portfolio_beta(x,m)[None,:]-1.)*m[:,None]
def sensitivity(our,other,market,days):
    # Descriptive diagnostics, not a new trade or a re-fit.
    if our.ndim==1:our=our[:,None]
    if other.ndim==1:other=other[:,None]
    da,ds=np.subtract(means(our),means(other))
    ex_a,ex_s=np.subtract(means(neutral(our,market)),means(neutral(other,market)))
    delta=our.mean(1)-other.mean(1)
    deltas=[]
    groups=pd.DatetimeIndex(days).to_period('Q')
    for q in groups.unique():
        good=groups!=q
        deltas.append(np.subtract(means(our[good]),means(other[good])))
    delta_q=np.array(deltas)
    use=np.argsort(delta)[:-5]
    dropa,drops=np.subtract(means(our[use]),means(other[use]))
    if other.shape[1] in (1,our.shape[1]):
        wr=np.array([np.subtract(means(our[:,i]),means(other[:,i%other.shape[1]])) for i in range(our.shape[1])])
        nw=(wr.min(1)>0).sum()
    else:nw=-1
    return dict(da=da,ds=ds,own_beta=portfolio_beta(our,market).mean(),ref_beta=portfolio_beta(other,market).mean(),adj_ar=ex_a,adj_sr=ex_s,
        del5_ar=dropa,del5_sr=drops,quarters=len(deltas),all_q=(delta_q.min(1)>0).sum(),worst_q_ar=delta_q[:,0].min(),worst_q_sr=delta_q[:,1].min(),seeds=nw)
def stack(arr,keys):
    return np.column_stack([arr[v] for v in keys])
class Paths:
    def __init__(self,k):
        self.k=k
        with np.load(VIZ/f'live_{k}.npz') as v:
            self.n=int(v['year']);self.days=v['dates'];self.market=v['market']
        self.old=table('baseline_audit.csv')
        self.top=pd.concat([table(i+'_refs.csv.gz') for i in ('final','gated')],ignore_index=True)
        self.top=self.top[self.top.ref=='all49'].set_index(['policy','direction','phase'])
        with np.load(VIZ/'ref_paths.npz') as v:self.ref={name:v[name] for name in v.files}
        assert np.array_equal(self.ref[k+'_date'],self.days)
        with np.load(VIZ/f'follow_{k}.npz') as v:
            self.flat={key:v[key] for key in v.files if key.endswith('__flat')}
        with np.load(VIZ/f'gpaths_{k}.npz') as v:
            self.switch={key:v[key] for key in v.files if key.endswith('__switch') or '__main__' in key}
        self.origin={};self.nets={}
        for nm,code in [('flat','continuity'),('switch','swref')]:
            xx=[]
            for part in ['classic','factors']:
                key=f'{code}_{part}_{k}' if nm=='flat' else f'{code}_{k}_{part}'
                x=pd.read_csv(VIZ/(key+'.csv.gz'))
                x=x[(x.policy==nm)&(x.phase=='year')]
                xx.append(x)
                with np.load(VIZ/(key+'.npz')) as v:
                    self.nets[nm,part]=v['net']
                    assert np.array_equal(v['dates'],self.days)
            self.origin[nm]=pd.concat(xx,ignore_index=True)
    def matched(self,di,pol,ph,metric):
        r=self.top.loc[(pol,di,ph)]
        m=r[metric+'_name'];arm=r[metric+'_arm']
        if m in ['MarketBeta','EqualWeight','RidgeMVTO']:v=lookup(di,arm,m,{})
        else:
            f=self.origin[pol];q=f[(f.model==m)&(f.arm==arm)&((f.origin==di)|~f.origin.isin(DIRS))].sort_values('seed')
            assert len(q) in [1,3] and q.part.nunique()==1,(di,pol,m,arm,len(q))
            v=self.nets[pol,q.part.iloc[0]][q.id.astype(int)].T
        sl=periods_for(self.n)[ph]
        diff=abs(means(v[sl])[int(metric=='sharpe')]-r[metric])
        assert diff<1.e-6,(di,pol,ph,metric,m,arm,diff)
        return v,m+'@'+arm
    def orig(self,di,ph,metric,scope='all49'):
        f=self.old
        row=f[(f.direction==di)&(f.phase==ph)&(f.metric==metric)&(f.scope==scope)].iloc[0]
        return self.ref[row.path],row.model+'@'+row.arm
    def strategy(self,di,pol,model='main'):
        src=self.flat if pol=='flat' else self.switch
        suffix='__'+model+'__'+pol
        if 'fixed_'+self.k+'__0'+suffix in src:return src['fixed_'+self.k+'__0'+suffix][:,None]
        return stack(src,[di+'__'+str(sd)+suffix for sd in SEEDS])
    def set(self,di,pol,ph):
        data={};names={}
        for nm in ['main','rawlag','fixed_energy','uniform','zero','nothing','energy_only','neural_only','no_attention','fixed_age','instant','no_aux','price','fsde_E','no_level_read','no_detail_read','no_beta','no_act','fixed','equal_d','raw20']:
            data[nm]=self.strategy(di,pol,nm)
        for name in ['FJ','EW','index']:data[name]=self.ref[di+'_'+name]
        if pol=='switch':
            for name in ['onlybeta','onlysign','off']:data[name]=self.strategy(di,name)
            data['flat']=self.strategy(di,'flat')
        for metric in ('ar','sharpe'):
            for ref in ('matched','filed','evening'):
                if ref=='evening' and ph!='year':continue
                key=ref+'_'+metric
                data[key],names[key]=(self.matched(di,pol,ph,metric) if ref=='matched' else self.orig(di,ph,metric,'evening' if ref=='evening' else 'all49'))
        sl=periods_for(self.n)[ph]
        return {name:v[sl] for name,v in data.items()},names
def calculate(t,ph,data,names,m,days,blocks=BLOCKS):
    out=[]
    original=data['main'];info={}
    for k,v in data.items():
        if k=='main':continue
        info[k]=sensitivity(original,v,m,days)
    for h in blocks:
        boot=block_test(data,h)
        for k,v in info.items():
            other=boot[k];diff=boot['main']-other
            rec=dict(**t,phase=ph,control=k,baseline=names.get(k,k),block=h,**v,**interval(diff))
            out.append(rec)
        for ref in ('matched','filed','evening'):
            if ref+'_ar' not in boot:continue
            # Fixed winner for each metric, not adaptive selection within each block.
            other=np.column_stack([boot[ref+'_ar'][:,0],boot[ref+'_sharpe'][:,1]])
            a=info[ref+'_ar'];s=info[ref+'_sharpe']
            rec=dict(**t,phase=ph,control=ref+'_both',baseline=names[ref+'_ar']+' | '+names[ref+'_sharpe'],block=h,
                da=a['da'],ds=s['ds'],adj_ar=a['adj_ar'],adj_sr=s['adj_sr'],del5_ar=a['del5_ar'],del5_sr=s['del5_sr'],
                worst_q_ar=a['worst_q_ar'],worst_q_sr=s['worst_q_sr'],**interval(boot['main']-other))
            out.append(rec)
    return out
def run():
    scorecard()
    base=rows_main()
    ti=time.perf_counter();out=[]
    for k in POOLS:
        resolver=Paths(k)
        for di in DIRS:
            if di[-1]!=k:continue
            for pol in ['flat','switch']:
                for ph,sl in periods_for(resolver.n).items():
                    data,names=resolver.set(di,pol,ph)
                    q=base[(base.policy==pol)&(base.phase==ph)&(base.direction==di)]
                    assert np.max(abs(np.array(means(data['main']))-q[['ar','sr']].mean().values))<1.e-6
                    out+=calculate(dict(pool=k,direction=di,policy=pol),ph,data,names,resolver.market[sl],resolver.days[sl])
        log('bootstrap',k,len(out),round(time.perf_counter()-ti,2))
    a=pd.DataFrame(out)
    write(a,VIZ/'paired_all.csv.gz')
    f=a[(a.block==20)|a.control.isin(['matched_both','filed_both','uniform','fixed_energy','rawlag'])]
    write(f,OUT/'paired.csv.gz')
    r=f[(f.block==20)&(f.control.isin(['matched_both','filed_both','uniform','fixed_energy','rawlag','no_attention','instant','fixed_age','FJ']))].copy()
    r['win']=(r.da>0)&(r.ds>0);r['lower']=(r.lo_ar>0)&(r.lo_sr>0);r['adjusted']=(r.adj_ar>0)&(r.adj_sr>0)
    r['omit']=(r.worst_q_ar>0)&(r.worst_q_sr>0);r['drop5']=(r.del5_ar>0)&(r.del5_sr>0)
    print(r[(r.policy=='switch')&(r.phase!='second')].groupby(['control','phase'])[['win','lower','adjusted','omit','drop5']].sum().to_string())
    for k in ['A','B','C']:
        with np.load(VIZ/f'history_{k}.npz') as v:
            u={key:v[key] for key in v.files}
        data={'main':stack(u,[f'main__{sd}__switch' for sd in SEEDS]),'index':u['market'],'EW':u['equal_weight__0__native'],
             'flat':stack(u,[f'main__{sd}__flat' for sd in SEEDS])}
        for nm in ('rawlag','fixed_energy','uniform','none'):data[nm]=u[nm+'__0__switch']
        if k=='A':ext=[]
        ext+=calculate(dict(pool=k,direction=k+'_'+k,policy='switch'),'historic',data,{},u['market'],u['dates'],[20,60])
    write(ext,OUT/'history_interval.csv.gz')
if __name__=='__main__':run()
