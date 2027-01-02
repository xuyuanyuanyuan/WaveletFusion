"""Cross-sectional emphasis on stocks close to the fixed target. No change to the allocation or account."""
from relative import *
from scipy.special import expit
def candidates(c,b,s):
    z=b.z;long=c['beta240'];a=c['act'];ind=c['ind120'];sector=c['sector120']
    q=c['response'];d=c['defence'];t=c['long_down'];y=c['beta60'];act=c['activity']
    level=z(d+t)
    slow=z(level-y)
    balanced=z(s+q+.5*a)
    delta=z(long-y)
    return dict(core=balanced,stock=s,positive=z(s+level),active=z(s+level+act),
        gap=z(s+level+delta),stale=z(s+q+slow),large=z(balanced+c['size']),cycle=z(balanced+sector),
        slow=z(s+level+slow),new=z(s+q+delta),tier=z(s+z(c['peer']+t)+.5*a),peer=z(s+level+sector),
        steep=z(s+.5*level+delta),rev=z(s+q+delta+.5*act),balanced=z(s+q+delta+.5*sector),
        track=z(s+c['rawlag']+level),scaled=z(s+level+ind),test=z(balanced+.5*delta+.5*sector),
        guard=z(s+c['hedged']+level),slope=z(s+q+t+delta),dynamic=z(s+q+.5*slow+.5*act),
        core_trend=z(balanced+c['raw60']),drift=z(balanced+c['hedged']),lowvol=z(s+c['peer']-c['vol']))
def fitset(b):
    distances=abs(b.beta-b.common[:,None]);scale=np.sqrt(((b.beta-b.common[:,None])**2*b.v).sum(1)/b.v.sum(1))
    order=np.argsort(np.argsort(np.where(b.v,distances,np.inf),axis=1),axis=1)
    rank=order/b.v.sum(1,keepdims=True)
    return dict(plain=np.ones_like(rank),local=expit(12.*(.4-rank)),near=expit(20.*(.25-rank)),
        balanced=.5+.5*expit(12.*(.4-rank)),shift=1.-.7*expit(12.*(.4-rank)),
        away=.2+.8*(rank.clip(0.,1.)),decay=np.exp(-distances/.7),none=np.ones_like(rank))
def fit_signal(b,s,rad,name,how):
    z=b.z
    if name=='none':
        r=z(s+.7*(b.common[:,None]-1.)*z(b.beta))
    elif name=='plain':r=s
    else:r=z(s*rad[name])
    if how=='sell':return z(np.minimum(r,0.)**3)
    if how=='top2':
        n=(b.v.sum(1)*.02).astype(int)
        y=np.sort(np.where(b.v,-r,np.inf),axis=1)[np.arange(len(r)),n]
        return z((r+y[:,None]).clip(0.))
    if how=='spread':return z(np.tanh(r)*np.exp(abs(r.clip(-4.,4.))*1.25))
    if how=='bottom':return z(-((-r)-1.).clip(0.))
    if how=='smooth':
        u=reshape(b,r,'top5')
        return z(pd.DataFrame(u).ewm(span=10,adjust=False).mean().to_numpy())
    return reshape(b,r,how)
def run(k):
    b,c,s,n=setup(k);pm=b.param();q=[];rows=[];rad=fitset(b);signals0=candidates(c,b,s)
    def evaluate(cfg):
        nm,ctrl,how=cfg
        u=fit_signal(b,signals0[nm],rad,ctrl,how)
        return observed_path(b,u,pm,n,dict(pool=k,signal=nm,control=ctrl,how=how))
    ti=time.perf_counter()
    jobs=itertools.product(signals0,rad,['plain','power','top5','top2','square','sell','bottom','spread','smooth'])
    with ThreadPoolExecutor(max_workers=5) as ex:rows=list(ex.map(evaluate,jobs))
    log(k,len(rows),round(time.perf_counter()-ti,1))
    return pd.DataFrame(rows)
if __name__=='__main__':
    import itertools
    r=[]
    for k in POOLS:
        f=VIZ/f'strict_s3_{k}.csv.gz'
        if not f.exists():write(run(k),f)
        r.append(pd.read_csv(f));gc.collect()
    q=pd.concat(r,ignore_index=True)
    z=compare(q,['signal','control','how'],True)
    cols=['year_ar','year_sr','full_ar','full_sr','second_total']
    print('all',sum(z.year_win==3),sum((z.year_win==3)&(z.full_win==3)))
    print(z.loc[z.year_min.nlargest(5).index,cols].round(2).to_string())
    print(z.loc[z.gain.nlargest(4).index,cols].round(2).to_string())
    s=z[['year_win','full_win','second_win','year_min','full_min','second_min','gain']].copy()
    s.columns=s.columns.get_level_values(0);write(s.reset_index(),OUT/'strict_feasible.csv.gz')
