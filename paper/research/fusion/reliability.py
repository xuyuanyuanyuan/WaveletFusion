"""Separate reliability for level and signed change. Small mechanism study on local models only."""
from coherence import *
KEYS=['equal','global','neural','weak','calm','energy','confirm','volume','agree','quiet','historical','ratio']
def calibration(pp,alpha):
    h=smooth96(pp.x,torch.as_tensor(alpha,device=DEV,dtype=torch.float32))
    x=pp.x[:,MEM-1:]
    u,v,e,j,t=h.unbind(-1)
    a,q,w,i,f=x.unbind(-1)
    pair=lambda x,y:torch.stack((x,y),2)
    zz=pair(a,q)
    cf=zz.tanh()*pair(u,v).tanh()
    return {'equal':torch.zeros_like(zz),'calm':-zz.abs(),'energy':2.*pair(e,e),
        'confirm':cf*2.,'volume':zz.tanh()*pair(f,f).tanh()*2.,
        'agree':2.*pair(a.tanh()*q.tanh(),a.tanh()*q.tanh()),
        'quiet':-2.*pair(w,w),'historical':-2.*(zz-pair(u,v)).abs(),
        'ratio':pair(w-e,w-e).clip(-2.,2.)}
@torch.no_grad()
def primitives(pp,b,net,alpha=None):
    g=components(net,pp,b)
    if alpha is None:alpha=net.alpha().item()
    pr=calibration(pp,alpha)
    pr.update(global_=g.raw,neural=g.raw-g.prior,weak=.5*(g.raw-g.prior))
    pr['global']=pr.pop('global_')
    return pr,g
def price(pp,b,level,detail,withmeta=False):
    q=pp.x[:,MEM-1:]
    a=level.softmax(-1);d=detail.softmax(-1)
    ha=(a*q[...,0]).sum(-1)*pp.raw[:,MEM-1:,2]/.02
    hd=(d*q[...,1]).sum(-1)
    vec=torch_z(torch.stack([ha,hd],-1),pp.valid)
    val=to_dense(pp,b,vec.cpu().numpy())
    if withmeta:return b.z(val.sum(-1)),val,torch.stack([a,d],2)
    return val
def run_one(phase,k):
    b,pp,c,m=operands(k,phase)
    pv=calibration(pp,.75);t0=time.perf_counter()
    # Use all seeds and one local origin; average neural logits for mechanism triage.
    # Final results must trade each individual seed separately.
    neural=[];original=[]
    for sd in SEEDS:
        g=components(checkpoint(phase,k,sd),pp,b)
        neural.append(g.raw-g.prior);original.append(g.raw)
    signal=torch.stack(neural).mean(0)
    pv['global']=torch.stack(original).mean(0)
    pv['neural']=signal;pv['weak']=signal*.5
    for nm in ['calm','energy','confirm','volume']:
        pv[nm+'+']=pv[nm]+signal*.5
    levels=['equal','global','neural','calm','energy','confirm','volume','quiet','historical','ratio','calm+','energy+','confirm+','volume+']
    details=['equal','global','neural','calm','energy','confirm','volume','quiet','historical','ratio','calm+','energy+','confirm+','volume+']
    x={key:price(pp,b,v[:,:,0],v[:,:,1]) for key,v in pv.items()}
    configs=[('flat','mix',.5),('flat','response',0.),('unit','response',0.)]
    par=ratios(b)
    def play(pair):
        a,d=pair
        z=b.z(x[a][:,:,0]+x[d][:,:,1])
        out=[]
        for bu,ctrl,w in configs:
            k0=b.z(z+c['response']+w*c['act'])
            path=b.fast(k0,par[bu]);r=path[:,0];bm=b.market
            out.append(dict(phase=phase,pool=k,level=a,detail=d,control=ctrl,budget=bu,ar=ar(r),sr=sr(r),mdd=mdd(r),
                 beta=np.cov(r,bm)[0,1]/np.var(bm,ddof=1),to=100*path[:,1].mean()))
        return out
    with ThreadPoolExecutor(max_workers=5) as tp:
        rows=[line for result in tp.map(play,product(levels,details)) for line in result]
    log('reliability',k,phase,len(rows),round(time.perf_counter()-t0,1))
    return pd.DataFrame(rows)
def report(df):
    keys=['level','detail','control','budget']
    x=df.pivot(index=keys,columns=['phase','pool'],values='sr')
    y=df[df.phase=='year'].pivot(index=keys,columns='pool',values='ar')
    u=x['year'].copy()
    dev=x.drop('year',axis=1,level=0)
    u['early']=dev.mean(1);u['worst']=dev.min(1)
    u['annual']=u[['A','B','C']].mean(1)
    u['long']=.5*(u.early+u.annual)
    u['margin']=(u[['A','B','C']]-[1.7552,2.1217,2.8392]).min(1)
    for k in POOLS:u['ar_'+k]=y[k]
    write(u.reset_index(),OUT/'reliability.csv')
    write(df,VIZ/'reliability_all.csv.gz')
    for tag in ['long','early','margin']:
        print(tag,u.nlargest(6,tag).round(3).to_string())
    print('safety',u[(u.margin>=.45)&(u.early>.65)].nlargest(6,'early').round(3).to_string())
if __name__=='__main__':
    rows=[]
    for ph in ['24a','24b','val','year']:
        for k in POOLS:
            path=VIZ/f'reliability_{k}_{ph}.csv.gz'
            if path.exists():out=pd.read_csv(path)
            else:out=run_one(ph,k);write(out,path);gc.collect()
            rows.append(out)
    report(pd.concat(rows,ignore_index=True))
