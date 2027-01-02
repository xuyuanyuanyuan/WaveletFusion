"""Factorial separation of signal strength, policy, and market exposure."""
from books import *
from wavebank import *
from concurrent.futures import ThreadPoolExecutor
def candles(p,days,lag=5):
    # Inputs for the explicit fixed-scale reference, calculated independently of the scan.
    t=p.t;v=t['valid'][days]
    r=t['ret'].clip(-.3,.3)
    s=np.sqrt(rolling(r*r,120)).clip(.005,.1)
    sigma=s[days-lag]
    u=prefix(np.log1p(r))
    z=lambda x:standard(x,v,3.)
    def band(start,end,j):
        q=np.zeros_like(sigma,dtype='f8')
        for i in range(start,end+1):
            q+=np.arcsinh(wave_pair(None,i,days-lag,sigma,u)[j])
        return z((q if j else q*sigma)/(end+1-start))
    a=band(5,16,0)
    d=band(17,48,1)
    return a,d,standard(a+d,v)
def context(p,book):
    if 'industry' not in p.t:
        with np.load(p.p/'tape.npz',allow_pickle=False) as f:
            for k in ('industry','amount'):p.t[k]=f[k]
    t=p.t;r=t['ret'].clip(-.3,.3);days=book.days
    q=t['benchmark_tr']
    br=np.r_[0.,q[1:]/q[:-1]-1.]
    z=lambda x:book.z(x,3.)
    def part(h,mask):
        freq=rolling(mask,h)
        m=rolling(br[:,None]*mask,h)
        co=rolling(r*br[:,None]*mask,h)-m*rolling(r*mask,h)/freq.clip(.02)
        v=rolling(br[:,None]**2*mask,h)-m*m/freq.clip(.02)
        return z(co[days]/v[days].clip(1.e-8))
    def beta(h):
        m=rolling(br,h)
        co=rolling(r*br[:,None],h)-m[:,None]*rolling(r,h)
        v=rolling(br**2,h)-m**2
        return z(co[days]/v[days,None].clip(1.e-8))
    b240=beta(240)
    down=part(120,t['live']&(br[:,None]<0))
    slow=part(240,t['live']&(br[:,None]<0))
    peer=z(pastgrp(b240,t['industry'][days],book.v))
    u=prefix(np.log1p(r));px={str(h):z(window(u,days,h)) for h in (20,60,120,240)}
    amt=np.log(t['amount'].clip(1.))
    amt=np.where(np.isfinite(amt)&t['live']&(t['amount']>1),amt,np.nan)
    for j in range(1,len(amt)):amt[j]=np.where(np.isfinite(amt[j]),amt[j],amt[j-1])
    amt=np.nan_to_num(amt)
    amount=z(rolling(amt,240)[days]);activity=z((rolling(amt,10)-rolling(amt,120))[days])
    indact=z(pastgrp(z(rolling(amt,60)[days]),t['industry'][days],book.v))
    sector=book.z(down+peer)
    safe=book.z(down+slow)
    a,d,w=candles(p,days)
    co={'fixed':w,'level':a,'detail':d,'response':sector,'stressed':safe,'defence':down,'long_down':slow,'peer':peer,
        'beta240':b240,'beta60':book.z(book.beta),'zero':np.zeros(book.shape),'act':amount,'actgroup':indact,
        'activity':activity,'liquid':book.z(amount+activity+indact),'raw':book.z(px['20']+px['60']),'raw20':px['20'],
        'raw60':px['60'],'raw120':px['120'],'raw240':px['240'],'prior':book.flat([trend.trend_at(t,i,p.ids[i],-np.ones(len(p.ids[i])))[0] for i in days])}
    if hasattr(book,'Q'):co['Q']=book.z(book.Q)
    for nm in ['fixed','raw20','raw','raw60','raw120','prior','act','level','detail']:
        co[nm+'_joint']=book.z(co[nm]+sector)
    return co
def run(key):
    p=Pool(key);b=Book(p,'year')
    c=context(p,b)
    rec=[]
    for score in ['zero','response','fixed','fixed_joint','raw','raw_joint','raw20_joint','level_joint','detail_joint','prior','Q','beta60','stressed','act_joint']:
        x=b.z(c[score])
        for label,lv in [('common',None),('flat',1.),('tilt',1.5)]:
            for bp in (6.,12.):
                par=b.param(lv=lv,bp=bp)
                rec.append((score,label,bp,x,par))
    def do(t):
        tag,lv,bp,x,par=t
        return dict(pool=key,name=tag,budget=lv,bp=bp,**record(b,x,par))
    with ThreadPoolExecutor(max_workers=5) as g:
        res=pd.DataFrame(g.map(do,rec))
    r=pd.read_csv(OUT/'recheck.csv')
    exact=[]
    for nm,tag in [('response','response'),('fixed','wave'),('fixed_joint','pair'),('raw20_joint','raw_trend'),('raw_joint','plain_mix')]:
        u=res[(res.name==nm)&(res.budget=='tilt')&(res.bp==12)].iloc[0]
        w=r[(r.name==tag)&(r.k==key)&(r.rule=='1.50')].iloc[0]
        exact.append(max(abs(w.ar-u.ar),abs(w.sharpe-u.sr)))
    log(key,'fixed reference max diff',max(exact))
    assert max(exact)<.005
    return res
if __name__=='__main__':
    df=pd.concat([run(k) for k in POOLS])
    write(df,OUT/'matched.csv')
    print(df[df.name.isin(['fixed_joint','Q','response','zero'])].pivot(index=['budget','bp','name'],columns='pool',values=['ar','sr','beta']).round(2).to_string())
