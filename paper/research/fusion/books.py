"""Exact execution for published accounts. A compiled mirror is used for screening."""
from bridge import *
import ctypes as ct
from anchor import readbase
import functools
@functools.lru_cache(None)
def native():
    lib=ct.CDLL(str(VIZ/('sim_'+sha(ROOT/'replay.cpp')[:10]+('.dll' if os.name=='nt' else '.so'))))
    f=lib.simulate
    f.argtypes=[ct.c_int]*3+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*7+[ct.c_double]*2
    f.restype=ct.c_int
    return f
def standard(x,v,clip=None):
    if x.ndim==3 and v.ndim==2:
        v=v[:,:,None]
    n=v.sum(1,keepdims=True).clip(1)
    u=np.where(v,x,0.)
    mu=u.sum(1,keepdims=True)/n
    diff=np.where(v,u-mu,0.)
    sd=np.sqrt((diff*diff).sum(1,keepdims=True)/n)
    z=diff/sd.clip(1.e-12)
    if clip is not None:return standard(np.clip(z,-clip,clip),v)
    return z
def ema(x,span,delay=0):
    if span<=1 and not delay:return x
    assert span>=1
    q=2./(1.+span)
    return lfilter([0.]*delay+[q],[1.,q-1.],x,axis=0)
def smooth(z,v,h):
    if h<=1:return z
    cat=z.ndim==3
    zz=v[:,:,None] if cat else v
    d=ema(np.where(zz,z,0.),h)
    counts=ema(zz.astype(float),h)
    return standard(d/counts.clip(.1),v)
def pack(p,days,z):
    h=np.zeros((len(days),p.row.shape[1])+z[0].shape[1:],dtype=float)
    for j,i in enumerate(days):h[j,p.ids[i]]=z[j]
    return h
def unpack(p,days,z):return [x[p.ids[i]] for i,x in zip(days,z)]
def numpy64(x):return np.ascontiguousarray(x,dtype='f8')
class Book:
    def __init__(self,p,phase,anchors=True):
        self.p=p;self.k=p.key
        self.phase=phase
        self.days=a=dates(p,phase) if isinstance(phase,str) else np.array(phase)
        assert np.all(np.diff(a)==1)
        self.v=v=p.t['valid'][a]
        self.shape=v.shape
        self.n,self.dim=v.shape
        self.obs=observations(p,a)
        self.ids=[p.ids[i] for i in a]
        self.beta=beta=pack(p,a,[u.beta for u in self.obs])
        self.common=np.array([u.level for u in self.obs])
        self.default=np.ones(v.shape)
        self.market=p.t['benchmark_tr'][a+1]/p.t['benchmark_tr'][a]-1
        account=Account(p,bps=15,lots=True)
        self.star=numpy64(account.star)
        self.tax=account.tax
        self.cn=int(account.cn)
        self.events=np.full((self.n,33),-1.,dtype='f8')
        for j,i in enumerate(a):
            rows=account.actions.get(i+1,[])
            assert len(rows)<=6
            for t,row in enumerate(rows):self.events[j,t*5:t*5+5]=row
        self.tape=numpy64(np.stack([p.t[k][a+1] for k in ('overnight','intraday','cashadj','raw_open','raw_close','buy','sell')]+[v,beta],1))
        assert np.all(np.isfinite(self.tape[:,:3]))
        if anchors:
            self.base=pack(p,a,readbase(p,a))
            self.trend,self.input,self.fac,self.Q,self.clock,self.text=self.base.transpose(2,0,1)
    def z(self,x,clip=None):return standard(x,self.v,clip)
    def flat(self,values):return pack(self.p,self.days,values)
    def parts(self,x):return unpack(self.p,self.days,x)
    def param(self,lv=None,bp=6.,curv=.010,eta=.003,gamma=.018,fee_scale=1.,cash=0.):
        if lv is None:lv=self.common
        out=np.column_stack(np.broadcast_arrays(lv,bp,curv,eta,gamma,fee_scale,1.-np.asarray(cash),np.ones(self.n))[:7])
        assert np.isfinite(out).all() and out[:,6].min()>.01 and out[:,6].max()<=1.
        return numpy64(out)
    def fast(self,z,par,rg=None,fee=.0015,start=0,end=None):
        if rg is None:rg=self.default
        if end is None:end=self.n
        s=slice(start,end)
        ans=np.empty((end-start,6))
        rc=native()(len(ans),self.dim,self.cn,self.tape[s],self.star,self.events[s],numpy64(z[s]),numpy64(par[s]),numpy64(rg[s]),ans,fee,self.tax)
        if rc:raise ArithmeticError(f'Projection/equity at {self.k}, {rc+start}')
        return ans
    def exact(self,z,par,rg=None,fee=.0015,start=0,end=None,audit=False,detail=False):
        if end is None:end=self.n
        s=slice(start,end)
        a=Account(self.p,bps=fee*1.e4,lots=True,audit=audit)
        raw=[]; holdings=[]
        for j in range(start,end):
            x=self.obs[j];ids=x.ids
            lv,bp,curv,eta,gamma,scale,ratio=par[j]
            mu=z[j,ids]*(bp*1.e-4)
            if rg is None and ratio==1.:
                delta,err,b=execute(a,x,mu,risk_load(x,lv,gamma,0.),curv,eta,scale)
            else:
                delta,err,b=custom(a,x,mu,par[j],rg[j,ids] if rg is not None else np.ones(len(ids)))
            d=a.execute(x.i,delta)
            d.update(exposure=b,target_beta=lv,commission=(d['cost']-d['tax'])*2./3.,slip=(d['cost']-d['tax'])/3.,
                delisted_order=(self.p.t['withdrawn'][x.i+1]&(delta>0)).sum(),kkt=err)
            raw.append(d)
            if detail:holdings.append(a.h/d['after'])
        df=pd.DataFrame(raw)
        assert (df.date==self.p.d[self.days[s]+1]).all()
        assert np.max(abs((df.net+1.).cumprod()-df.after/a.start))<1.e-9
        assert np.max(abs(df.cost-(df.turnover*fee+df.sell*a.tax)*(1.+df.carry)))<1.e-10
        assert df.cash.min()>=-1.e-10 and df.err.max()<1.e-9
        if detail:return df,np.stack(holdings)
        return df
def custom(a,x,mu,params,rg):
    # Independent reference implementation of the diagonal, partially-invested extension.
    from scipy.optimize import brentq
    lv,bp,k,eta,gamma,scale,ratio=params
    nav=a.cash+a.h.sum();old=a.h/nav;u=old[x.ids]
    d=k*rg+eta
    cap=np.maximum(.02,u)
    def at(q):
        m=mu-k*rg*u-q*x.beta
        left=m-a.cb*scale;right=m+a.cs*scale
        def w(v):
            return np.minimum(np.maximum(u+(np.maximum(left-v,0.)+np.minimum(right-v,0.))/d,0.),cap)
        root=brentq(lambda v:w(v).sum()-ratio,(left-d*(cap-u)).min()-1.e-5,(right+d*u).max()+1.e-5,xtol=1.e-16,rtol=2.e-15)
        return w(root)
    def eq(q):return q-gamma*((at(q)@x.beta)-ratio*lv)
    q=brentq(eq,-1.,1.,xtol=1.e-16,rtol=2.e-15)
    target=at(q)
    err=max(abs(eq(q)),abs(target.sum()-ratio))
    assert err<1.e-8 and (target-cap).max()<1.e-10 and (target>=0).all()
    inv=1.
    ex=max(0.,old.sum()-u.sum())
    for _ in range(6):
        dv=inv*target-u
        inv=1.-a.cb*np.maximum(dv,0.).sum()-a.cs*(ex+np.maximum(-dv,0.).sum())
    h=target*inv
    assert abs(h.sum()-ratio*inv)<1.e-8
    move=-old;move[x.ids]+=h;move[abs(move)<1.e-10]=0.
    return move*nav,err,target@x.beta
def record(book,z,par,rg=None,fee=.0015,starts=(0,),burn=0):
    allvals=[]
    for start in starts:
        a=book.fast(z,par,rg,fee,start)[max(0,burn-start):]
        r=a[:,0]
        m=book.market[len(book.market)-len(a):]
        vals=dict(ar=ar(r),sr=sr(r),mdd=mdd(r),beta=np.cov(r,m)[0,1]/np.var(m,ddof=1),
                  excess=ar(r)-ar(m),to=a[:,1].mean()*100,cost=a[:,2].mean()*1.e4,ir=sr(r-m),total=np.prod(1+r)*100-100)
        allvals.append(vals)
    return {k:np.mean([v[k] for v in allvals]) for k in allvals[0]}
def validate():
    rows=[]
    for key in POOLS:
        p=Pool(key)
        book=Book(p,'full')
        for i,z in enumerate([book.Q,book.trend,book.Q+.25*book.clock,book.Q+.25*book.text,np.zeros_like(book.Q),book.beta]):
            z=book.z(z)
            par=book.param()
            start=time.perf_counter()
            a=book.fast(z,par)
            t=time.perf_counter()-start
            df=book.exact(z,par)
            b=df[['net','turnover','cost','cash','exposure','sell']].to_numpy()
            err=abs(a-b)
            rows.append(dict(key=key,model=i,net=err[:,0].max(),ending=abs(ar(a[:,0])-ar(b[:,0])),maxdiff=err.max(),fast=t,heavy=time.perf_counter()-start-t))
            log(key,i,'error',err[:,0].max(),err.max(),'time',round(t,3),round(rows[-1]['heavy'],3))
            assert err.max()<5.e-8
        rg=np.exp(.25*book.z(book.beta))
        q=book.param(lv=1.+np.linspace(-.2,.4,book.n),bp=10.,cash=.2)
        z=book.z(book.Q)
        a=book.fast(z,q,rg,end=24)
        b=book.exact(z,q,rg,end=24)
        err=abs(a-b[['net','turnover','cost','cash','exposure','sell']].to_numpy())
        log(key,'extra',err.max())
        assert err.max()<5.e-8
        rows.append(dict(key=key,model='ext',net=err[:,0].max(),maxdiff=err.max()))
        del p,book;gc.collect()
    write(rows,OUT/'mirror_checks.csv')
if __name__=='__main__':validate()
