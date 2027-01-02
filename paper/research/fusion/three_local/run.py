"""One-market replays. No cross-market weights or target-day tuning at any step."""
from train import HERE,ALLOW,kernel,load,dayset,context_new,Historical,HistoryBook,Slice,panel_long
from update_model import *
from train import HERE,ALLOW,kernel,load,dayset,context_new,Historical,HistoryBook,Slice,panel_long
from factorial import make_labels
from scipy.signal import lfilter
from scipy.stats import rankdata
from itertools import product
import evidence as ev
from collections import defaultdict
from pathlib import Path
import gc,sys,hashlib,json
B=HERE/'results'
B.mkdir(exist_ok=True)
SPEC=dict(mode='endpoint',how='rank',h=5,w=42,style='positive',rate=-.25,ratio=.75)
assert SPEC==selected()
def market(k,era):
    if era=='old':
        p=Historical(k)
        phases=list(map(str,range(2017,2024)))
        parts=[p.dates(int(y),int(y)) for y in phases]
        b=HistoryBook(p,np.concatenate(parts))
    else:
        p=Pool(k)
        with np.load(p.p/'tape.npz') as io:
            for name in ('amount','industry'):p.t[name]=io[name]
        phases=(['24a','24b','val'] if era=='early' else [])+['year','ext']
        parts=[dayset(p,n) for n in phases]
        b=Book(p,np.concatenate(parts),anchors=False)
    assert np.all(np.diff(b.days)==1)
    spans={'total':slice(None)}
    end=0
    for n,q in zip(phases,parts):
        spans[n]=slice(end,end+len(q));end+=len(q)
    if era=='early':spans['pre']=slice(0,spans['val'].stop)
    return b,phases,parts,spans

def feedback_bank(b,parts):
    # Fit online using only matured targets. Carry the EMA across training boundaries.
    p=b.p;days=b.days
    start=max(340,days[0]-WARM)
    idx=np.arange(start,days[-1]+1);w=days[0]-start
    assert w>=100
    signals={};evidence={};cols=['I','F']
    carry={ch:np.zeros((len(idx),16)) for ch in cols}
    memory={}
    for i,d in enumerate(parts):
        small=Slice(p,d);t=lightweight(p,small)
        res=responses(p,t,5)
        for ch in cols:
            hist=carry[ch];piece=res['rank',ch]
            if i:
                ix=t.d[6:t.w]-start
                assert abs(hist[ix]-piece[6:t.w]).max()<2e-5
            ix=slice(None) if i==0 else slice(t.w,None)
            hist[t.d[ix]-start]=piece[ix]
            a=2./43
            val=lfilter([a],[1.,a-1.],hist,axis=0)[d-start]
            pos=d-days[0]
            if ch not in memory:memory[ch]=np.zeros((len(days),16))
            memory[ch][pos]=val
            q=val/np.sqrt((val*val).mean(-1,keepdims=True)+1e-6)
            weights={'active':q.clip(0),'equal':np.ones_like(q),
                     'rotate':np.roll(q.clip(0),8,axis=1),'abs':np.abs(q),
                     'linearIC':np.sign(q)*np.abs(q),'rolling':rolling(hist,42)[d-start].clip(0.)}
            inp=t.channels[ch][t.w:]
            for tag,weight in weights.items():
                if (ch,tag) not in signals: signals[ch,tag]=np.zeros(b.shape)
                dst=signals[ch,tag]
                z=np.einsum('tnf,tf->tn',inp,weight,optimize=True)
                dst[pos]=pool(small,t,z)
        del t,res;gc.collect();torch.cuda.empty_cache()
    for ch in cols:
        # Diagnostic uses next outcomes only after generating every actual model input.
        value=memory[ch];y=carry[ch][w+6:];x=value[:-6]
        assert len(value)==len(days) and len(y)==len(x)
        assert np.array_equal(days[:-6]+6,days[6:])
        active=x.clip(0)
        active=active/active.sum(1,keepdims=True).clip(1e-15)
        a=np.argsort(x,axis=1)
        take=np.take_along_axis(y,a,1)
        m=(x-x.mean(1,keepdims=True))* (y-y.mean(1,keepdims=True))
        rho=m.mean(1)/(x.std(1)*y.std(1)).clip(1e-15)
        h1=take[:,-4:].mean(1)-take[:,:4].mean(1)
        delta=np.sum(active*y,1)-y.mean(1)
        assert rho.max()<=1.+1e-8
        ok=(active.sum(1)>.5)&(np.abs(y).sum(1)>0)
        evidence[ch]=dict(rho=rho,topminusbottom=h1,excess=np.where(ok,delta,np.nan),active=ok.astype(float))
    out={tag:b.z(.25*signals['I',tag]+.75*signals['F',tag]) for tag in weights}
    # Independent reference implementation in the predecessor study.
    if len(parts)==1:
        orig=updated_signals(b,SPEC)[0]
        np.testing.assert_allclose(out['active'],orig['main'],atol=1e-9,rtol=1e-9)
        np.testing.assert_allclose(out['equal'],orig['frozen'],atol=1e-9,rtol=1e-9)
    return out,evidence

@torch.no_grad()
def scores(pp,b,k,phase):
    outputs={}
    def one(sd,name,z):
        assert np.isfinite(z).all() and np.max(np.abs(z[~b.v]))<1e-8
        outputs[sd,name]=z
    meta=[]
    for sd in SEEDS:
        for variant in ALLOW:
            net,rec=load(k,'year' if phase=='ext' else phase,variant,sd)
            assert rec['last_exit']<pp.days[0] and rec['pool']==k
            assert not net.cross.weight.requires_grad
            if variant=='local':
                s=router_state(pp,b,net)
                z,raw,prob=energy_score(s,'no_attention',True)
                # Report the actual weights, with all normalized overlapping widths retained.
                weights0=prob.cpu().numpy()
                avg=basis()@np.arange(1,121)
                D=weights0@avg
                ok=pp.valid.cpu().numpy()
                for j,track in enumerate(['level','detail']):
                    means=np.sum(D[:,:,j]*ok,axis=0)/ok.sum(0)
                    meta.append(dict(pool=k,part=phase,seed=sd,track=track,alpha=rec['alpha'],d=means.mean(),
                    d_time=means.std(),d_stock=np.nanstd(np.where(ok,D[:,:,j],np.nan),axis=0).mean(),
                    model=rec['state'],last_exit=rec['last_exit']))
                one(sd,variant,z)
                one(sd,'neural_alone',energy_score(s,'neural_only'))
                one(sd,'no_level',b.z(raw[:,:,1]))
                one(sd,'no_detail',b.z(raw[:,:,0]))
                if sd==SEEDS[0]:
                    for n,v in [('fixed','fixed_energy'),('uniform','uniform'),('energy_now','energy_now')]:
                        one(0,n,energy_score(s,v))
                del s,prob,weights0,D
            else:
                # Deliberately bypass router_state and any learned-order read for fixed kernels.
                u=components(net,pp,b)
                diff=u.raw-u.prior
                en=pp.x[...,2]
                if variant=='instant':
                    et=en[:,95:]
                else:
                    ker=kernel(variant,en.device)
                    n=en.shape[1]-95
                    mat=torch.nn.functional.pad(ker.flip(0),(n-1,n-1)).unfold(0,en.shape[1],1).flip(0)
                    sx=en.transpose(1,-1).contiguous()
                    et=(sx.flatten(0,-2)@mat.T).view(*sx.shape[:-1],n).transpose(1,-1)
                    if variant=='power75':
                        np.testing.assert_allclose(et.cpu().numpy(),smooth96(en,en.new_tensor(.75)).cpu().numpy(),atol=1.e-7)
                z,_,_=price(pp,b,2.*et+.5*diff[:,:,0],2.*et+.5*diff[:,:,1],True)
                one(sd,variant,z)
                del u,et,en,diff
    return outputs,meta

def build(b,phases,parts):
    p=b.p;features={};stock={};weights=[]
    for ph,d in zip(phases,parts):
        print('signals',p.key,ph,len(d),flush=True)
        sub=Slice(p,d);c=context_new(p,sub)
        pp=panel_long(p,d)
        data,info=scores(pp,sub,p.key,ph)
        weights.extend(info)
        for source,target in [(data,stock),(c,features)]:
            for k,v in source.items():
                if k not in target:target[k]=np.empty(b.shape,dtype=v.dtype)
                target[k][d-b.days[0]]=v
        del pp,data,sub,source,c,v;gc.collect();torch.cuda.empty_cache()
    return stock,features,weights

def interventions(b,c,stock,adj,era):
    def pick(x,feedback='active'):
        if feedback=='none':return blended(b,c,x)
        return corrected(c,b,x,adj[feedback],SPEC)
    for (sd,name),x in stock.items():
        z=pick(x)
        yield sd,name,z,'switch'
        if name=='local':
            for j in ['equal','none','rotate','abs','linearIC','rolling']:
                yield sd,'fb_'+j,pick(x,j),'switch'
            yield sd,'fb_direct',corrected(c,b,x,adj['active'],dict(rate=.25)),'switch'
            yield sd,'dual_gate',z,'off'
            yield sd,'fb_none_dual',pick(x,'none'),'off'
            yield sd,'no_gate',z,'flat'
            yield sd,'no_bg',b.z(.75*x-.25*adj['active']),'switch'
            if era=='strict':
                yield sd,'original',z,'original'
                yield sd,'doublefee',z,'fee'
                yield sd,'lag1',z,'lag1'
                yield sd,'bare',x,'flat'
                yield sd,'long_leg',z,'onlybeta'
                yield sd,'sign_only',z,'onlysign'
                yield sd,'low_h',z,'width28'
                yield sd,'high_h',z,'width32'
        elif name=='fixed':
            for j in ['equal','none']:yield sd,'energy_'+j,pick(x,j),'switch'
    m=c['rawlag']
    yield 0,'momentum',pick(m),'switch'
    yield 0,'momentum_dual',pick(m),'off'
    yield 0,'trend_only',blended(b,c,m,'rawlag'),'switch'
    yield 0,'simple',blended(b,c,m,'rawlag'),'off'
    yield 0,'bg_only',blended(b,c,np.zeros_like(m),'background'),'switch'
    yield 0,'bg_off',blended(b,c,np.zeros_like(m),'background'),'off'
    yield 0,'raw20',pick(c['raw20']),'switch'

def orders(b,g,z,kind):
    if kind=='flat':return z,b.param(1.,12.),.0015
    if kind=='original':return z,b.param(),.0015
    if kind in ('fee','lag1'):
        x,pm=allocation(b,z,g)
        if kind=='fee':return x,pm,.003
        x=np.concatenate([np.zeros_like(x[:1]),x[:-1]])
        pm=np.concatenate([pm[:1],pm[:-1]])
        return x,pm,.0015
    x,pm=allocation(b,z,g,kind)
    return x,pm,.0015

def assess(k,era):
    code=sha(Path(__file__))
    path=B/f'{era}_{k}'
    if path.with_suffix('.json').exists():
        t=json.loads(path.with_suffix('.json').read_text())
        assert t['code']==code
        return
    print('prepare',k,era,flush=True)
    b,phases,parts,spans=market(k,era)
    rew=ev.contents(('updated_' if era=='strict' else 'upd_'+era+'_')+k)
    g=conditions(b)
    assert np.array_equal(g['gate'],rew['gate']) and np.array_equal(b.p.d[b.days+1],rew['days' if era=='strict' else 'date'])
    np.testing.assert_allclose(b.market,rew['market'],atol=1.e-12)
    adj,diag=feedback_bank(b,[b.days] if era=="strict" else parts)
    stock,c,weights=build(b,phases,parts)
    labels={}
    if era=='strict':
        for ph in ('year','ext'):
            for h in (5,20):labels[ph,h]=make_labels(b,c,spans[ph],h)
    paths=dict(market=b.market,gate=g['gate'],off=g['off'],level=g['level'],days=b.p.d[b.days+1],signals=b.p.d[b.days])
    for name,data in diag.items():
        for tag,y in data.items():paths['feedback_'+name+'_'+tag]=y
    rows=[];tests=[];ledger=[]
    print('orders',k,era,flush=True)
    validate=[]
    for sd,name,z,kind in interventions(b,c,stock,adj,era):
        used,pm,fee=orders(b,g,z,kind)
        a=b.fast(used,pm,fee=fee)
        ident=f'{name}__{sd}'
        assert ident not in paths
        rcheck=np.nan
        if era=='strict' and name in ('local','fixed','momentum','average','exponential','instant','fb_none','fb_equal','uniform','power75'):
            df=b.exact(used,pm)
            cols=['net','turnover','cost','cash','exposure','sell']
            rcheck=np.max(abs(df[cols].to_numpy()-a))
            assert rcheck<1.e-7 and df.kkt.max()<1.e-9
            a[:,0]=df.net
            if name=='local':
                daily=df[['date','net','turnover','cost','cash','exposure','max_weight','held','kkt']].copy()
                daily.insert(0,'signal',paths['signals']);daily.insert(0,'seed',sd)
                daily.insert(0,'pool',k)
                daily['score_hash']=[hashlib.sha256(val.tobytes()).hexdigest() for val in used]
                ledger.append(daily)
        name0={'fixed':'fixed_energy','momentum':'rawlag','uniform':'uniform'}
        if era=='strict':name0.update({'local':'no_attention','energy_equal':'fixed_energy_plain','energy_none':'fixed_energy_only','raw20':'raw20'})
        if name in name0:
            chk=rew[f'{k}_{k}__{sd}__'+name0[name] if sd else f'fixed_{k}__0__'+name0[name]]
            err=abs(chk-a[:,0]).max()
            assert err<1e-7,(era,k,name,sd,err)
            validate.append([name,sd,float(err)])
        paths[ident]=a[:,0].copy()
        if name=='local':
            paths['ledger__'+str(sd)]=a
            if era=='old':paths['stress__'+str(sd)]=b.missing_cost(used,pm)[:,0]
        for ph,sl in spans.items():
            row=dict(pool=k,era=era,part=ph,variant=name,seed=sd,days=len(a[sl]),kind=kind,
                     mirror_error=rcheck,**metrics(a[sl],b.market[sl]))
            if (ph,5) in labels and name in ['local','fixed','uniform','fb_none','fb_equal','fb_rotate','momentum','instant','average','exponential','power75','bg_only','simple','bare','no_bg','no_gate','long_leg','trend_only','no_level','no_detail','fb_direct']:
                for h in (5,20):
                    pairs=labels[ph,h](used)
                    paths[f'ranks__{ident}__{ph}__{h}']=pairs
                    row['rank'+str(h)]=pairs[:,0].mean()
                    row['partial'+str(h)]=pairs[:,1].mean()
            rows.append(row)
        if name=='local' and sd==17:print('reference',k,era,validate[-1:],flush=True)
    assert len(validate)>=3
    write(rows,B/f'{era}_{k}.csv.gz')
    write(weights,B/f'{era}_{k}_width.csv')
    if ledger:write(pd.concat(ledger,ignore_index=True),B/f'{era}_{k}_ledger.csv.gz')
    save(path.with_suffix('.npz'),**paths)
    dump(dict(pool=k,era=era,code=code,days=b.n,verified=validate,training=sha(HERE/'train.py'),model=sha(OUT/'update_lock_v2.json'),file=sha(path.with_suffix('.npz'))),path.with_suffix('.json'))
    print('complete',era,k,'rows',len(rows),'accounts',len(rows)//len(spans),'paths',len(paths),flush=True)
    del b,stock,adj,paths,c,labels;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('eras',nargs='+',choices=['strict','early','old'])
    cli.add_argument('--pools',nargs='+',default=list('ABC'),choices=list('ABC'))
    a=cli.parse_args()
    for era in a.eras:
        for k in a.pools:assess(k,era)
