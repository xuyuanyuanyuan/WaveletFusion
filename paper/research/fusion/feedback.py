"""Local delayed payoff feedback for 16 overlapping Haar basis functions. No lookahead label transforms."""
from speed_run import *
from response import observed_path
from scipy.special import softmax
from scipy.stats import rankdata
from concurrent.futures import ThreadPoolExecutor
HORIZONS=[1,5,20]
WARM=220
def bank_data(p,days,with_pp=False):
    n=days[0];assert days[0]>=WARM+340
    d=np.arange(n-WARM,days[-1]+1)
    assert np.array_equal(d[WARM:],days)
    pp=get_panel(p.key,d,False,lag=5)
    mask=p.t['valid'][d];valid=mask[:,pp.keys];r=pp.raw[:,MEM-1:,2]
    x=pp.x[:,MEM-1:];v=pp.valid
    Z=lambda x:torch_z(x,v).transpose(0,1).contiguous().cpu().numpy()
    A,D,E,I,Q=x.unbind(-1)
    a=Z(A*r.unsqueeze(-1));q=Z(D);i=Z(I);f=Z(A*Q.tanh())
    y=Z(Q);e=Z(E)
    alls=dict(A=a,D=q,I=i,F=f,V=y,E=e)
    cols=pp.keys
    if not with_pp:del pp
    del x,A,D,E,I,Q,r
    g=controls(p,d,cols)
    pack=np.stack([g[j].T for j in ['sector','beta','vol','raw20']],-1)
    return NS(d=d,valid=valid,keys=cols,channels=alls,ctrl=pack,w=WARM,bookday=days,pp=pp if with_pp else None)
def settled(p,t,h,shock=None):
    day=t.d;v=t.valid
    y=p.labels(h)[day][:,t.keys].astype(float)
    end=day+h+1
    eligible=v&np.isfinite(y)
    if shock is not None:
        y[end>shock]*=-1
    # Ignore unobserved rows in order to prevent an invalid final endpoint becoming a feature.
    eligible[end>day[-1]]=False
    clean=rankdata(np.where(eligible,y,np.nan),axis=1,nan_policy='omit')
    z=standard(clean,eligible)
    P=t.ctrl
    fit=np.einsum('tnf,tn,tnj->tfj',P,eligible,P,optimize=True)
    u=np.einsum('tnf,tn->tf',P,z)
    a=np.linalg.solve(fit+np.eye(4)[None]*1.e-3,u[...,None])[...,0]
    resid=standard(z-np.einsum('tnf,tf->tn',P,a),eligible)
    close=standard(np.nan_to_num(y),eligible,3.)
    return eligible,dict(rank=z,resid=resid,returnz=close),end
def responses(p,t,h,shock=None):
    good,target,end=settled(p,t,h,shock)
    used=good.sum(1);assert end[0]-t.d[0]==h+1
    def pack(value):
        mat=np.zeros_like(value,dtype='f8')
        count=used[:,None].clip(1)
        part=np.where(used[:,None]>=60,value/count,0.)
        ix=np.flatnonzero(end<=t.d[-1]);ix2=end[ix]-t.d[0]
        assert (t.d[ix2]==t.d[ix]+h+1).all()
        mat[ix2]=part[ix]
        return mat
    out={}
    for nm,x in t.channels.items():
        for tag,y in target.items():
            out[tag,nm]=pack(np.einsum('tnf,tn->tf',x,y,optimize=True))
        out['tail',nm]=pack(np.einsum('tnf,tn->tf',np.where(abs(x)>1.3,np.sign(x),0.),target['returnz'],optimize=True))
        # A change of one endpoint on a weekly scale; never wrap around.
        q=np.zeros_like(x);q[5:]=x[5:]-x[:-5]
        out['delta',nm]=pack(np.einsum('tnf,tn->tf',q,target['rank'],optimize=True))
    return out
def history(t,q,n):
    # Conditional average over the latest 120 fully realized starts. Efficient prefix form for short and long memory.
    v=q
    if n==120:y=rolling(v,n)
    else:
        a=2./(n+1.)
        y=lfilter([a],[1.,a-1.],v,axis=0)
    w=y[t.w:]
    z=w/np.sqrt((w*w).mean(-1,keepdims=True)+1.e-6)
    return z
def pool(b,t,u):
    x=np.zeros(b.shape)
    x[:,t.keys]=u
    return b.z(x,3.)
def sections(b,t,res,how,n,cats,kind):
    # Softmax distributions or signed corrections across scales. All stocks share the delayed performance state.
    def f(ch):
        w=history(t,res[how,ch],n)
        if kind=='soft':w=softmax(w*2.5,-1)
        elif kind=='profitable':w=softmax(w*2.,-1)*np.tanh(w)
        elif kind=='contrast':w=w-w.mean(-1,keepdims=True)
        elif kind=='slope':pass
        else:raise ValueError(kind)
        u=t.channels[ch][t.w:]
        return pool(b,t,np.einsum('tnf,tf->tn',u,w,optimize=True))
    return b.z(sum(f(ch) for ch in cats))
def updates(p,t,grid):
    for h in HORIZONS:
        res=responses(p,t,h)
        for nm,w,ch,kind in grid:
            yield (h,nm,w,ch,kind),res
def jobs():
    return [(how,span,ch,kind) for how in ('rank','resid','delta','tail','returnz') for span in (12,42,120) for ch in ['AD','A','D','ADI','IF','V','E'] for kind in ['soft','slope','contrast']]
def blend_rule(b,q,stock,rate):
    if rate==1:return q
    return b.z((1.-abs(rate))*stock+rate*q)
def screen(k):
    b,ps=prep(k);n=ps[0][0].n;c=panel_context(ps);g=conditions(b)
    stock=np.mean([stock_only(ps,k,sd) for sd in SEEDS],0)
    r=addenda(b,c)
    del ps;gc.collect()
    t=bank_data(b.p,b.days)
    log('feedback prepared',k,t.valid.shape)
    ti=time.perf_counter()
    def run(cf,res):
        h,how,w,ch,style=cf
        y=sections(b,t,res,how,w,ch,style)
        out=[]
        for rate in (.15,.35,.65,1.,-.2):
            z=blended(b,c,blend_rule(b,y,stock,rate),background=r)
            s,pm=allocation(b,z,g)
            out.append(observed_path(b,s,pm,n,dict(pool=k,h=h,how=how,w=w,channel=ch,style=style,rate=rate)))
        return out
    f=[];rows=[]
    with ThreadPoolExecutor(max_workers=5) as ex:
        for i,(cf,res) in enumerate(updates(b.p,t,jobs())):
            f.append(ex.submit(run,cf,res))
            if len(f)>9:rows.extend(f.pop(0).result())
            if i and i%315==0:log('feedback',k,i*5,round(time.perf_counter()-ti,1))
        for z in f:rows.extend(z.result())
    return pd.DataFrame(rows)
def goals():
    ctrl=pd.read_csv(OUT/'speed_res.csv.gz')
    fixed=ctrl[ctrl.seed==0][['pool','phase','ar','sr','total']]
    ref=pd.read_csv(OUT/'wrapped_refs.csv.gz');ref=ref[(ref.ref=='all49')&(ref.policy=='blend')].copy()
    ref['pool']=ref.direction.str[-1];ref['sr']=ref.sharpe
    return pd.concat([ref[fixed.columns],fixed]).groupby(['pool','phase']).max()
def aggregate(df,name='feedback',cols=['h','how','w','channel','style','rate']):
    goal=goals()
    assert not df.duplicated(cols+['pool']).any()
    v=df.set_index(cols+['pool']).sort_index()
    annual=[]
    for ph in ['year','full','second']:
        x='total' if ph=='second' else 'ar'
        ga=v[ph+'_'+x].unstack('pool')-goal.xs(ph,level=1)[x]
        gs=v[ph+'_sr'].unstack('pool')-goal.xs(ph,level=1).sr
        annual.append(pd.concat({ph:np.minimum(ga/50,gs)},axis=1))
    t=pd.concat(annual,axis=1)
    p=t[['year','full']]
    out=pd.DataFrame(dict(beats=(p>0).sum(1),worst=p.min(1),ave=p.mean(1),ext=t['second'].min(1),
        year=(t['year']>0).sum(1),full=(t['full']>0).sum(1),second=(t['second']>0).sum(1)))
    out=out.sort_values(['beats','worst','ave'],ascending=False).reset_index()
    write(out,OUT/(name+'_search.csv.gz'))
    print('leaders',out.head(5).round(4).to_string(index=False))
    top=out.iloc[0]
    print(df.merge(pd.DataFrame([top[cols]]),on=cols)[['pool','year_ar','year_sr','full_ar','full_sr','second_total','second_sr']].round(3).to_string(index=False))
    print('counts',out.beats.value_counts().sort_index().to_dict())
if __name__=='__main__':
    check();check_gate();choose()
    q=[]
    for k in POOLS:
        f=VIZ/f'feedback_{k}.csv.gz'
        if not f.exists():write(screen(k),f)
        q.append(pd.read_csv(f));gc.collect();torch.cuda.empty_cache()
    aggregate(pd.concat(q))
