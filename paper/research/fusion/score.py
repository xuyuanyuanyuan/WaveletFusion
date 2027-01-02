"""Validation-only model selection and fixed-optimizer annual diagnostics."""
from network import *
from books import Book, smooth, standard, record
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import rankdata
def predarray(pp,book,pred,dates=None):
    val=np.zeros(book.shape+(pred.shape[-1],),dtype='f8')
    val[:,pp.keys,:]=pred.transpose(1,0,2) if dates is None else pred[:,dates].transpose(1,0,2)
    assert np.count_nonzero(book.v)==pp.v.sum() if dates is None else np.count_nonzero(book.v)==pp.v[:,dates].sum()
    return val
def prediction(net,pp,book,detail=False):
    x,g=infer(net,pp,detail=detail)
    return predarray(pp,book,x),g
def process_preds(x,book):
    s=book.z(x[:,:,:3],3.)
    q=book.z(np.log(x[:,:,3:].clip(1.e-8)),3.)
    return np.concatenate([s,q],axis=-1)
def direct(z,book):
    return book.z(.4*z[:,:,0]+.6*z[:,:,1])
def qlikev(x,y):
    return np.log(x)+y/x
class Measure:
    def __init__(self,book):
        self.book=book
        p=book.p;v=book.v
        a=book.days
        self.learn=[]
        for h in [5,20]:
            y=p.labels(h)[a]
            ok=np.isfinite(y)&v
            ok[a+h+1>a[-1]+1]=False
            ranks=rankdata(np.where(ok,y,np.nan),axis=1,nan_policy='omit')
            self.learn.append((ok,standard(ranks,ok),standard(np.nan_to_num(y),ok)))
        s=p.t
        j=a[:-5]
        t=s['intraday'][1:-1]*(s['overnight'][2:]+s['cashadj'][2:])-1.
        m=s['live'][1:-1]&s['live'][2:]
        d=j[:,None]+np.arange(5)
        future=t[d]
        self.active=v[:-5]&m[d].all(1)
        risk=np.where(self.active,future.__pow__(2).mean(1),0.)
        down=np.where(self.active,future.clip(max=0).__pow__(2).mean(1),0.)
        self.risk=risk;self.down=down
    def info(self,z,x):
        out={}
        for h,(m,r,y) in zip([5,20],self.learn):
            t=m.sum(1)>50
            p=standard(z,m)
            ranks=rankdata(np.where(m,z,np.nan),axis=1,nan_policy='omit')
            q=standard(ranks,m)
            out[f'ri{h}']=np.mean(((r*q).sum(1)/m.sum(1).clip(1))[t])
            out[f'ic{h}']=np.mean(((y*p).sum(1)/m.sum(1).clip(1))[t])
        for key,col,real in [('ql',3,self.risk),('dl',4,self.down)]:
            v=x[:-5,:,col][self.active]
            out[key]=np.mean(qlikev(v.clip(1.e-9),real[self.active]))
        return out
def validate_model(book,mm,pp,pred,meta,phase,history):
    x=predarray(pp,book,pred)
    zz=process_preds(x,book)
    z=direct(zz,book)
    q=mm.info(z,x)
    rec=[]
    if phase=='val': starts=(0,10,20);burn=21
    else: starts=(0,);burn=0
    for name,s in [('direct',z),('Qplus',book.z(book.Q+.5*z)),('Qdown',book.z(book.Q-.5*zz[:,:,4])),('down',-zz[:,:,4])]:
        par=book.param()
        if phase=='val': result=record(book,s,par,starts=starts,burn=burn)
        else:
            y=book.fast(s,par)
            result=record(book,s,par)
            if history is not None:history[(meta['direction'],meta['arm'],meta['seed'],name)]=y[:,:3]
        rec.append(dict(**meta,**q,readout=name,**result))
    return rec
def validation(args):
    rows=[]
    for seed in args.seeds:
        for k in args.pools:
            p=Pool(k)
            book=Book(p,'aligned' if args.phase=='val' else 'year')
            mm=Measure(book)
            pp=panel(k,book.phase,False)
            assert (pp.indices==book.days).all()
            target=VIZ/'diagnostics'/args.phase/f'{k}_{seed}.csv'
            ledger=VIZ/'diagnostics'/args.phase/f'{k}_{seed}.npz'
            if target.exists() and not args.redo:
                prior=pd.read_csv(target)
                if set(prior.arm)==set(args.arms) and set(prior.epoch)==set(args.epochs):
                    rows.extend(prior.to_dict('records'));continue
            tasks=[];hist={} if args.phase=='year' else None
            t0=time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as worker:
                for d in DIRS:
                    if d[-1]!=k:continue
                    src=d.split('_')[0]
                    for arm in args.arms:
                        for e in args.epochs:
                            path=pathof(args.phase,src,arm,seed,e)
                            if not path.exists() and args.defer:
                                for step in range(700):
                                    if path.exists():break
                                    time.sleep(2)
                            net=restore(path,arm)
                            x,_=infer(net,pp)
                            meta=dict(direction=d,seed=seed,arm=arm,epoch=e,pool=k)
                            tasks.append(worker.submit(validate_model,book,mm,pp,x,meta,args.phase,hist))
                            if len(tasks)>8:tasks[-9].result()
                            del x,net
            rec=[x for f in tasks for x in f.result()]
            log(args.phase,k,seed,len(rec),'seconds',round(time.perf_counter()-t0,2))
            write(rec,target)
            if hist is not None:
                save(ledger,**{'_'.join(map(str,key)):value for key,value in hist.items()})
            rows+=rec
            del book,p,pp,mm,tasks,hist;gc.collect()
    df=pd.DataFrame(rows)
    label='diagnostics_'+args.phase+'_'+''.join(map(str,args.seeds))
    write(df,VIZ/(label+'.csv.gz'))
    summary=df.groupby(['arm','epoch','readout','pool'],as_index=False).mean(numeric_only=True)
    write(summary,OUT/(label+'.csv'))
    for group in ['direct','Qplus']:
        a=summary[summary.readout==group].groupby(['arm','epoch'])[['ri5','ri20','ql','dl','ar','sr','to']].mean()
        log(group,'averaged across markets')
        print(a.round(5).to_string(),flush=True)
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('phase',choices=['val','year'])
    pa.add_argument('--pools',nargs='+',default=list(POOLS))
    pa.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    pa.add_argument('--epochs',nargs='+',type=int,default=[2,4,6])
    pa.add_argument('--arms',nargs='+',default=ARMS+['F','R'])
    pa.add_argument('--redo',action='store_true')
    pa.add_argument('--defer',action='store_true')
    args=pa.parse_args()
    validation(args)
