"""Score-only interventions. The nightly optimizer and full daily beta schedule remain unmodified."""
from switch import *
from gate_live import conditions
def shapes():
    return ['plain','positive','square','cubic','hinge','power','tails','top5','top10','above','rel','bend']
def reshape(b,z,rule):
    if rule=='plain':return z
    if rule=='positive':return b.z(z.clip(0.))
    if rule=='square':return b.z(z.clip(0.)**2)
    if rule=='cubic':return b.z(z.clip(0.)**3)
    if rule=='power':return b.z(z**3)
    if rule=='tails':return b.z(z*abs(z))
    if rule=='hinge':return b.z((z-1.5).clip(0.))
    if rule=='above':return b.z((z-1.).clip(0.))
    if rule=='bend':return b.z(.25*z+z.clip(0.)**2)
    if rule=='rel':return b.z(np.exp(z.clip(-5.,5.)*1.5))
    if rule in ['top5','top10']:
        n=(b.v.sum(1)*(int(rule[3:])*.01)).astype(int)
        y=np.sort(np.where(b.v,-z,np.inf),axis=1)[np.arange(len(z)),n]
        return b.z((z+y[:,None]).clip(0.))
    raise ValueError(rule)
def signals(b,c,s):
    Z=b.z
    q=c['response'];p=c['defence'];t=c['long_down'];a=c['act'];u=c['activity'];j=c['actgroup']
    x=c['beta240'];y=c['beta60'];d=c['peer'];v=c['vol']
    pe=Z(c['peer']+t)
    m=Z(s+q+.5*a)
    r0={'locked':m,'stock':s,'response':q,'long':t,'short':p,'stale':Z(x-y),'beta240':x,'slope':Z(p-y),
        'beta':Z(s+x),'down':Z(s+p),'downs':Z(s+p+t),'longest':Z(s+t),'rank':Z(s+pe+.5*a),'peer':Z(s+d),
        'momentum':Z(s+c['rawlag']),'shortest':Z(s+2.*p),'weighted':Z(s+2.*q),'level':Z(s+c['level']),
        'activity':Z(s+u+j),'active':Z(m+u),'style':Z(s+c['liquid']),'sector':Z(s+x+d),'low':Z(m-v),'exclude':Z(m-a),
        'scale':Z(s+t+u),'flow':Z(s+p+.5*u),'control':Z(q+.5*a),'slows':Z(s+t+p+.5*a),'all':Z(s+q+t+a),
        'paired':Z(s+p+t+d),'recent':Z(s+p+u+j),'responsive':Z(s+q+t),'premium':Z(m+c['raw20']),
        'offset':Z(s+Z(x-y)),'absolute':Z(s+q+Z(x-y)),'spread':Z(s+p-y),'timing':Z(s+c['level']+p+t),
        'logvol':Z(s+d-v),'defensive':Z(s+c['peer']+c['rawlag']+p-y),'difference':Z(s+Z(p-y)),
        'upside':Z(s+Z(p+t-y)),'spike':Z(s+t-y),'market':Z(s+x-y),'rebound':Z(s+p+x-y),
        'rotation':Z(s+t+q-.5*y),'beta_adj':Z(m-.5*y),'activity_slope':Z(s+p+u-y),'new':Z(s+t+.5*a+.5*u)}
    return r0
def one(k):
    b,c,o,z,e=baseline_info(k);n=len(b.p.step('year'))
    with np.load(VIZ/f'price_{k}.npz') as f:s=np.mean([f[f'stock_{k}_{k}_{sd}'].astype(float) for sd in SEEDS],0)
    sig=signals(b,c,s)
    assert np.max(abs(sig['locked']-z))<1.e-9
    configs=[(nm,kind) for nm in sig for kind in shapes()]
    pm=b.param()
    def classify(conf):
        nm,kind=conf
        score=reshape(b,sig[nm],kind)
        a=observed_path(b,score,pm,n,dict(pool=k,model=nm,shape=kind))
        return a
    ti=time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as tp:rows=list(tp.map(classify,configs))
    log(k,len(rows),round(time.perf_counter()-ti,2))
    return pd.DataFrame(rows)
def analyze(q):
    z=compare(q,['model','shape'],True)
    cols=['year_ar','year_sr','full_ar','full_sr','second_total']
    print('beat all',sum(z.year_win==3),sum((z.year_win==3)&(z.full_win==3)))
    print(z.loc[z.year_min.nlargest(4).index,cols].round(2).to_string())
    print(z.loc[z.gain.nlargest(4).index,cols].round(2).to_string())
    print(z.loc['locked',cols].round(2).to_string())
    return z
if __name__=='__main__':
    r=[]
    for k in POOLS:
        f=VIZ/f'strict_s1_{k}.csv.gz'
        if not f.exists():write(one(k),f)
        r.append(pd.read_csv(f));gc.collect()
    z=analyze(pd.concat(r,ignore_index=True))
    s=z[['year_win','full_win','second_win','year_min','full_min','second_min','gain']].copy()
    s.columns=s.columns.get_level_values(0);write(s.reset_index(),OUT/'strict_shape.csv.gz')
