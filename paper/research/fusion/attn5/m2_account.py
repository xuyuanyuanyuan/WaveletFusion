"""Paired accounts on archived signals. Keep full date/fee/solver paths and comparisons."""
from m2_fit import OUT,D,F,R,env,torch,np,SEEDS,MODES,flush,json,sha,save,dump
from bridge import write,ar,sr,mdd,log,POOLS,pd
from backtest import inputs
import sys,time,gc
def feedback(k,b,c,adj):
    dest=OUT/f'{k}_correction.npz'
    if not dest.exists():
        t=env.lightweight(b.p,b)
        channels,res=env.components_now(b,t,env.SPEC)
        avg=env.tuned_series(b,t,res,('endpoint','rank',42,'avg'))
        save(dest,I=channels['I'],F=channels['F'],equal=env.pair_z(b,avg,.75))
        del channels,res,t
        flush()
    with np.load(dest) as d: q=dict(d)
    np.testing.assert_allclose(env.pair_z(b,q,.75),adj,atol=5e-8)
    return q
def run(k,phase='all'):
    timer=time.perf_counter()
    b,_,parts,_=env.market(k,'strict')
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    rows=[]
    base=pd.read_csv(R/f'daily_{k}_M2.csv',float_precision='round_trip')
    np.testing.assert_array_equal(base['gate'],g['gate'])
    np.testing.assert_array_equal(base['date'],b.p.d[b.days+1])
    np.testing.assert_array_equal(base['origin'],b.p.d[b.days])
    hist={}
    def scores(folder,model,tag=''):
        with np.load(folder/f'{k}_{model}.npz') as d:
            for name,expected in [('signal',b.p.d[b.days]),('trade',b.p.d[b.days+1]),('symbols',b.p.t['symbol'])]:
                np.testing.assert_array_equal(d[name],expected)
            return [d[tag+str(s)] for s in SEEDS]
    def avg(ss):
        return b.z(np.mean(ss,axis=0))
    xx=scores(R,'M2')
    x=avg(xx)
    core=env.blend_rule(b,adj,x,-.25)
    mom=b.z(core+.25*c['rawlag'])
    bg=env.addenda(b,c)
    act=.25*c['act']
    z=env.corrected(c,b,x,adj,env.SPEC)
    assert np.array_equal(mom, b.z(b.z(.75*x-.25*adj)+.25*c['rawlag']))
    np.testing.assert_allclose(z,b.z(mom+bg+act),atol=1.e-12)
    def book(name,signal,kind='switch',pm_override=None,verify=False):
        if kind=='flat':
            values=signal
            pm=b.param(1.,12.)
        else: values,pm=env.allocation(b,signal,g,kind)
        if pm_override is not None:pm=pm_override
        assert np.isfinite(values).all() and np.max(abs(values[~b.v]))==0
        path=b.fast(values,pm)
        assert np.isfinite(path).all()
        ret=path[:,0]
        hist[name]=ret
        if verify:
            df=b.exact(values,pm,fee=.0015)
            err=np.max(np.abs(ret-df.net.to_numpy()))
            assert err<1.e-7 and abs(ar(ret)-ar(df.net))<.0001 and df.kkt.max()<1.e-8
        rows.append(dict(pool=POOLS[k],case=name,days=len(ret),annual=ar(ret),full_minus_case=ar(base.net)-ar(ret),
                sharpe=sr(ret),mdd=mdd(ret),turnover=path[:,1].mean()*50,cost_bps=path[:,2].mean()*1e4,
                exposure=path[:,4].mean(),exact_daily_max=err if verify else None))
        return ar(ret)
    def from_core(name,raw,verify=False):
        return book(name,env.corrected(c,b,raw,adj,env.SPEC),verify=verify)
    def from_train(name,ss):
        from_core(name,avg(ss),verify=name in ('M2','no_mem','no_DtoA','no_A','no_D'))
        row=rows[-1]
        for seed,v in zip(SEEDS,ss):
            signed,pm=env.allocation(b,env.corrected(c,b,v,adj,env.SPEC),g)
            row[f'seed_{seed}']=ar(b.fast(signed,pm)[:,0])
        row['direct']=ar(b.fast(avg(ss),b.param(g['gate'],12.))[:,0])
        row['switched']=ar(b.fast(*env.allocation(b,avg(ss),g))[:,0])
    from_train('M2',xx)
    np.testing.assert_allclose(hist['M2'],base.net.to_numpy(),atol=1.e-8,rtol=1.e-8)
    print('confirmed',k,rows[0],flush=True)
    if phase=='table2':
        # The six paper controls only require M2 and the three retrained variants.
        with np.load(OUT/f'{k}_trace.npz', allow_pickle=False) as trace:
            np.testing.assert_array_equal(trace['signal'], b.p.d[b.days])
            np.testing.assert_array_equal(trace['symbols'], b.p.t['symbol'])
            from_core('one_scale',trace['one_scale'])
            for variant in ('no_A','no_D','no_mem'):
                from_train(variant,scores(OUT,variant))
            from_core('freeze',trace['freeze'])
        book('direct',x,'onlybeta')
    if phase in ('all','policy'):
        for model in ['M1','M2mean','M2self']:
            from_train(model,scores(R,model))
            old=pd.read_csv(R/f'metrics_{k}_{model}.csv',float_precision='round_trip')
            assert abs(rows[-1]['annual']-old.ar[0])<1e-5
        from_core('no_x_locked',avg(scores(R,'M2','off')))
        for tag,src in [('direct',x),('switch',x),('add_fb',core),('add_mom',mom),('add_bg',b.z(mom+bg))]:
            book(tag,src,'onlybeta' if tag=='direct' else 'switch')
            if tag in ('direct','switch'):
                ref=pd.read_csv(R/f'pure_{k}_M2_{tag}.csv',float_precision='round_trip')
                np.testing.assert_allclose(hist[tag],ref.net,atol=1.e-8,rtol=1.e-8)
        book('no_feedback',env.blended(b,c,x),verify=True)
        book('no_momentum',env.blended(b,c,core,'no_mom'))
        book('no_background',env.blended(b,c,core,'no_bg'),verify=True)
        book('no_act',env.blended(b,c,core,'no_act'))
        book('no_down120',b.z(mom+b.z(.5*c['long_down']+1.5*c['peer'])+act))
        book('no_down240',b.z(mom+b.z(c['defence']+1.5*c['peer'])+act))
        book('no_down',b.z(mom+b.z(c['peer'])+act))
        book('no_peer',env.corrected(c,b,x,adj,env.SPEC,'no_peer'))
        book('no_all_background',mom)
        book('no_sign',z,'onlybeta',verify=True)
        book('no_beta_switch',z,'onlysign',verify=True)
        book('no_gate',z,'flat',verify=True)
        book('only_bg',b.z(bg+act))
        book('no_stock_fb',b.z(c['rawlag']+bg+act))
        from_core('no_stock',np.zeros_like(x))
        from_core('replace_momentum',c['rawlag'])
        book('no_cost_in_solve',z,pm_override=b.param(g['gate'],12.,fee_scale=0))
        book('no_turn_penalty',z,pm_override=b.param(g['gate'],12.,eta=0.))
        book('no_beta_penalty',z,pm_override=b.param(g['gate'],12.,gamma=0.))
        book('no_concentration',z,pm_override=b.param(g['gate'],12.,curv=0.))
        book('neutral',z,pm_override=b.param(1.,0.,curv=1.,eta=0.,gamma=0.,fee_scale=0.))
        example=json.loads((OUT/f'{k}_trace.json').read_text('utf-8'))['example']
        today=np.where(b.p.d[b.days]==example['day'])[0][0]
        stock=np.where(b.p.t['symbol']==example['symbol'])[0][0]
        q=dict(stock=x,feedback=adj,afterfeedback=core,momentum=c['rawlag'],aftermom=mom,background=bg,activity=c['act'],
               signal=z,signed=env.allocation(b,z,g)[0])
        trace={key:float(val[today,stock]) for key,val in q.items()}
        assert abs(trace['stock']-example['combined'])<.00001
        trace.update(gate=float(g['gate'][today]),gate_days=int(g['gate'].sum()),total=b.n)
        dump(trace,OUT/f'{k}_account_example.json')
        with np.load(OUT/f'{k}_trace.npz') as a:
            np.testing.assert_array_equal(a['signal'],b.p.d[b.days])
            np.testing.assert_array_equal(a['symbols'],b.p.t['symbol'])
            for case in a.files:
                if case in ('signal','symbols'): continue
                from_core(case,a[case],verify=case=='flat_scale')
                if case=='match':assert abs(rows[-1]['full_minus_case'])<.035
                if case=='no_x':assert abs(ar(hist['no_x_locked'])-ar(hist['no_x']))<.035
        print('policy done',k,round(time.perf_counter()-timer,2),flush=True)
    if phase in ('all','fit'):
        for mode in MODES:
            ss=scores(OUT,mode)
            for sd,v in zip(SEEDS,ss):
                it=json.loads((OUT/f'{k}_{mode}_{sd}.json').read_text('utf8'))
                assert it['source']==sha(D/'m2_fit.py') and it['exit']=='2025-06-27' and it['seed']==sd and it['case']==mode
                assert abs(v[~b.v]).max()==0 and np.isfinite(v).all()
            from_train(mode,ss)
    if phase in ('all','fit'):
        q=feedback(k,b,c,adj)
        for tag,target in [('no_I_fb',q['F']),('no_F_fb',q['I']),('equal_fb',q['equal'])]:
            book(tag,env.corrected(c,b,x,target,env.SPEC))
        book('no_A_and_feedback',env.blended(b,c,avg(scores(OUT,'no_A'))))
        book('no_D_and_I',env.corrected(c,b,avg(scores(OUT,'no_D')),q['F'],env.SPEC))
        book('no_volume_all',env.corrected(c,b,avg(scores(OUT,'no_Q')),q['I'],env.SPEC,'no_act'))
    dest=OUT/f'{k}_{phase}'
    write(rows,dest.with_suffix('.csv'))
    save(dest.with_suffix('.npz'),trade=b.p.d[b.days+1],**hist)
    print('done',k,phase,len(rows),round(time.perf_counter()-timer,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        run(k,sys.argv[2] if len(sys.argv)>2 else 'all')
        flush()
