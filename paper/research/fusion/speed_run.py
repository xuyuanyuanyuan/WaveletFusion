"""One winner fixed by the documented order. Three independent positions per training direction."""
from paired import Paths,means,block_test,sensitivity,interval
from strict_run import *
from gated_run import scenarios
ACTIVE=['main','energy_only','fixed_age','no_attention','no_aux','instant','neural_only','no_level_read','no_detail_read','random','no_mom','no_act','no_bg','lag0','lag1']
UNTRAINED=['fixed_energy','uniform','rawlag','raw20','raw60','raw120','raw240','fixed','zero','background','mean_d','fixed_20mix']
def choose():
    top=pd.read_csv(OUT/'speed_search.csv.gz').iloc[0]
    assert top.feature=='mom0.25' and top.context=='blend' and top.u==1. and top.a==.25
    lock('speed_lock',dict(search=sha(OUT/'speed_search.csv.gz'),script=sha(ROOT/'speed.py'),protocol=sha(ROOT/'fusion_speed.md'),
        best=top.to_dict(),gate_lock=sha(OUT/'gate_lock.json'),code=sha(ROOT/'speed_run.py'),scope='exploration using both year and extension'))
def addenda(b,c):
    return b.z(c['defence']+.5*c['long_down']+1.5*c['peer'])
def blended(b,c,q,nm='main',background=None):
    if background is None:background=addenda(b,c)
    q=b.z(q+.25*c['rawlag']) if nm not in ('no_mom','background','rawlag') else q
    y=background if nm!='no_bg' else 0.
    a=.25*c['act'] if nm!='no_act' else 0.
    return b.z(q+y+a)
def speed_signal(b,ps,di,sd):
    c=panel_context(ps)
    raw=stock_only(ps,di.split('_')[0],sd)
    return blended(b,c,raw)
def local(k):
    b,ps=prep(k);c=panel_context(ps);g=conditions(b);n=ps[0][0].n
    bg=addenda(b,c);wr=[];scenario=[];paths=dict(days=b.p.d[b.days+1],year=n)
    def evaluate(s,di,sd,nm):
        score=blended(b,c,s,nm,bg)
        x,pm=allocation(b,score,g)
        run=b.fast(x,pm);err=np.nan
        if nm=='main' or sd==0:
            df=b.exact(x,pm)
            err=abs(run[:,0]-df.net).max()
            assert err<1.e-7
            run[:,0]=df.net
        if nm=='main':
            assert hashcheck(compose(b,s,c),di,sd)
            for tag,start,res in scenarios(b,x,pm,n,run):
                for ph,sl in periods_for(n).items():
                    if tag=='reset' and ph!='second':continue
                    start_at=max(start,sl.start or 0);stop_at=sl.stop or b.n
                    if stop_at<=start_at:continue
                    sl1=slice(start_at-start,stop_at-start);sl2=slice(start_at,stop_at)
                    scenario.append(dict(pool=k,direction=di,seed=sd,scenario=tag,phase=ph,**metrics(res[sl1],b.market[sl2])))
        for ph,sl in periods_for(n).items():
            wr.append(dict(pool=k,direction=di,seed=sd,variant=nm,phase=ph,err=err,**metrics(run[sl],b.market[sl])))
        if nm in ['main','no_mom','energy_only','no_attention','no_aux','instant','random','no_bg'] or sd==0:
            paths[f'{di}__{sd}__{nm}']=run[:,0]
    for nm in UNTRAINED:
        if nm in ['fixed_energy','uniform']:s=stock_only(ps,k,0,nm)
        elif nm=='mean_d':s=np.concatenate([fixed(pp,a)['uniform'] for a,pp,_ in ps])
        elif nm=='fixed_20mix':s=b.z(c['raw20']+c['raw60'])
        elif nm=='background':s=c['zero']
        else:s=c[nm]
        evaluate(s,'fixed_'+k,0,nm)
    panels={h:[(a,get_panel(k,a.days,False,lag=h)) for a,pp,_ in ps] for h in [0,1]}
    for di in DIRS:
        if di[-1]!=k:continue
        src=di.split('_')[0]
        for sd in SEEDS:
            main=frozen_gate(src,sd)
            states=[router_state(pp,a,main) for a,pp,c0 in ps]
            base=np.concatenate([energy_score(v) for v in states])
            for nm in ACTIVE:
                if nm in ('main','no_mom','no_act','no_bg'):s=base
                elif nm in ('instant','no_attention','no_aux','random'):
                    model=net_for('year',src,sd,nm)
                    s=np.concatenate([energy_score(router_state(pp,a,model),nm) for a,pp,c0 in ps])
                elif nm in ('lag0','lag1'):
                    h=int(nm[-1]);model=net_for('year',src,sd,'main',h)
                    s=np.concatenate([energy_score(router_state(pp,a,model)) for a,pp in panels[h]])
                else:s=np.concatenate([energy_score(v,nm) for v in states])
                evaluate(s,di,sd,nm)
        log('speed account',di)
    save(VIZ/f'speed_live_{k}.npz',**paths)
    write(scenario,VIZ/f'speed_stress_{k}.csv.gz')
    write(wr,VIZ/f'speed_res_{k}.csv.gz')
def spec(d):
    gx=['direction','pool','phase']
    k=d.groupby(gx+['variant'],as_index=False)[['ar','sr','beta','mdd','total','to']].mean()
    scores=k[k.variant=='main'].copy()
    g=pd.read_csv(OUT/'gated_metrics.csv.gz')
    fixed=g[(g.seed==0)&(g.policy=='switch')][['pool','model','phase','ar','sr','total']].rename(columns={'model':'variant'})
    assert len(fixed)==17*3*3
    c=k[k.variant.isin(UNTRAINED)][list(fixed.columns)]
    sets={'old17':fixed,'new12':c,'old_and_new':pd.concat([fixed,c])}
    refs=pd.read_csv(OUT/'direction_wins.csv.gz');refs=refs[refs.policy=='switch'].copy()
    refs=refs[refs.ref.isin(['filed_all49','matched_all49','filed_text33','matched_text33','jepa','evening','all_archives','filed_text20'])]
    items=[refs.rename(columns={'refar':'cap_ar','refsr':'cap_sr'})[gx+['ref','cap_ar','cap_sr']]]
    base=items[0][items[0].ref=='matched_all49']
    for name,group in sets.items():
        stats=group.groupby(['pool','phase'],as_index=False)[['ar','sr']].max().rename(columns=dict(ar='cap_ar',sr='cap_sr'))
        s=scores[gx].merge(stats,on=['pool','phase']);s['ref']=name
        items.append(s)
        p=pd.concat([base,s]).groupby(gx,as_index=False)[['cap_ar','cap_sr']].max()
        p['ref']='all49+'+name;items.append(p)
    for nm in ['fixed_energy','uniform','rawlag','background','fixed','mean_d','no_mom','no_attention','no_aux','instant','energy_only','no_level_read','no_detail_read','neural_only','random','no_bg','no_act','lag0','lag1']:
        item=k[k.variant==nm].rename(columns={'ar':'cap_ar','sr':'cap_sr'})
        metrics=['cap_ar','cap_sr'];ids=['pool','phase'] if nm in UNTRAINED else gx
        w=scores[gx].merge(item[ids+metrics],on=ids,validate='m:1')
        assert len(w)==33
        w['ref']=nm;items.append(w)
    x=scores.merge(pd.concat(items,ignore_index=True),on=gx)
    assert not x.duplicated(gx+['ref']).any()
    x['da']=x.ar-x.cap_ar;x['ds']=x.sr-x.cap_sr
    x['won']=((x.da>0)&(x.ds>0)).astype(int);x['strong']=((x.da>=5)&(x.ds>=.5)).astype(int)
    write(x,OUT/'speed_comp.csv.gz')
    c=x.groupby(['ref','phase'])[['won','strong']].sum().unstack()
    print(c.loc[['filed_all49','matched_all49','filed_text33','all49+old17','all49+old_and_new','fixed_energy','uniform','rawlag','no_mom','energy_only']].to_string())
    print(scores.groupby(['pool','phase'])[['ar','sr','total','mdd']].mean().round(3).to_string())
def confirm():
    res=[]
    for k in POOLS:
        v=Paths(k)
        with np.load(VIZ/f'speed_live_{k}.npz') as f:
            assert np.array_equal(f['days'],v.days)
            r={key:f[key] for key in f.files if '__' in key}
        for di in DIRS:
            if di[-1]!=k:continue
            for ph,sl in periods_for(v.n).items():
                data={nm:np.column_stack([r[f'{di}__{s}__{nm}'] for s in SEEDS])[sl] for nm in ['main','energy_only','no_attention','instant','no_mom','random']}
                for nm in ['fixed_energy','uniform','rawlag','mean_d','background']:
                    data[nm]=r[f'fixed_{k}__0__{nm}'][sl,None]
                controls,names=v.set(di,'switch',ph)
                for key in ['main','matched_ar','matched_sharpe','FJ','filed_ar','filed_sharpe']:
                    data[('switch' if key=='main' else key)]=controls[key]
                a=block_test(data,20)
                for nm in data:
                    if nm=='main':continue
                    res.append(dict(pool=k,direction=di,phase=ph,control=nm,
                        **sensitivity(data['main'],data[nm],v.market[sl],v.days[sl]),**interval(a['main']-a[nm])))
    write(res,OUT/'speed_paired.csv.gz')
if __name__=='__main__':
    check();check_gate();choose()
    for k in POOLS:
        if not (VIZ/f'speed_res_{k}.csv.gz').exists():local(k);gc.collect();torch.cuda.empty_cache()
    def merge(tag):
        q=pd.concat([pd.read_csv(VIZ/f'speed_{tag}_{k}.csv.gz') for k in POOLS])
        write(q,OUT/f'speed_{tag}.csv.gz')
        return q
    dat=merge('res');merge('stress')
    spec(dat);confirm()
