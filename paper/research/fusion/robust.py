"""Metrics and scenarios shared by our model and every substitutable competitor."""
from guard import *
MAIN_KEYS=['original','unit','flat','tilt','tight']
SCENARIOS=['standard','fee25','fee30','charge2','delay1','start10','start20','start40','start60','same0','same10','same20','same40','same60']
def periods_for(n):
    return {'year':slice(n),'second':slice(n,None),'full':slice(None)}
def metrics(a,q):
    r=a[:,0]
    beta=np.cov(r,q)[0,1]/np.var(q,ddof=1)
    return dict(ar=ar(r),sr=sr(r),mdd=mdd(r),total=np.expm1(np.log1p(r).sum())*100,
        beta=beta,alpha=(r.mean()-beta*q.mean())*25200.,to=a[:,1].mean()*100,cost=a[:,2].mean()*1.e4,
        vol=r.std(ddof=1)*np.sqrt(252)*100)
def stress_year(b,z,pm,n,data):
    # Starts in cash at the new date. "same" limits scoring to a common section.
    market=b.market[:n]
    y=data[:n];base=metrics(y,market)
    yield 'standard',base
    for fee in (25,30):
        u=b.fast(z,pm,fee=fee/10000.,end=n)
        yield 'fee'+str(fee),metrics(u,market)
    y2=y.copy();y2[:,0]-=y[:,2];y2[:,2]*=2.
    yield 'charge2',metrics(y2,market)
    lag=np.zeros(b.shape,dtype='f8')
    lag[1:n]=z[:n-1]
    # Missing/new constituents receive zero before re-standardizing.
    lag=b.z(lag)
    yield 'delay1',metrics(b.fast(lag,pm,start=1,end=n),market[1:])
    for v in (0,10,20,40,60):
        a=b.fast(z,pm,start=v,end=n) if v else y
        if v:yield 'start'+str(v),metrics(a,market[v:])
        yield 'same'+str(v),metrics(a[60-v:],market[60:])
def new_params(b):return {nm:p for nm,p in parameters(b).items() if nm in MAIN_KEYS}
def account_common(b,z):
    for name,pm in new_params(b).items():
        path=b.fast(z,pm)
        yield name,pm,path
def assert_frozen():
    lock=json.loads((OUT/'primary_lock.json').read_text(encoding='utf8'))
    assert all(sha(ROOT/n)==v for n,v in lock['code'].items())
    assert guard_choice()[0]=='baseline'
    return lock
