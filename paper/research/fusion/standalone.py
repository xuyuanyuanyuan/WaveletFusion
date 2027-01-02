"""Replay the two fixed models with the original Python account, stored weights and original data.
No native simulation library, forecast cache or newly trained weights required.
"""
from freeze_main import *
from gate_live import *
def prep(k):
    p=Pool(k)
    b=Book(p,'full',anchors=False)
    panels=[]
    for phase in ['year','ext']:
        a=Book(p,phase,anchors=False)
        pp=get_panel(k,a.days,False,lag=5)
        c=context(p,a)
        idx=a.days-4
        r=prefix(np.log1p(p.t['ret'].clip(-.3,.3)))
        c['rawlag']=a.z(r[idx]-r[idx-20],3.)
        panels.append((a,pp,c))
    assert np.array_equal(b.days,np.concatenate([v[0].days for v in panels]))
    return b,panels
def infer(panels,direction,seed):
    model=frozen_gate(direction.split('_')[0],seed)
    z=np.concatenate([compose(a,energy_score(router_state(pp,a,model)),c) for a,pp,c in panels])
    return z
def hashcheck(z,direction,seed):
    prev=pd.read_csv(OUT/'primary_audit.csv')
    old=prev[(prev.policy=='flat')&(prev.direction==direction)&(prev.seed==seed)].iloc[0]
    return hashlib.sha256(z.tobytes()).hexdigest()==old.score_hash
def show(di,sd):
    check();check_gate()
    b,ps=prep(di[-1]);n=len(ps[0][0].days)
    z=infer(ps,di,sd)
    h=hashcheck(z,di,sd)
    g=conditions(b)
    print('raw signal exact hash match',h,'device',DEV)
    for name,(s,pm) in [('main',(z,b.param(1.,12.))),('switch',allocation(b,z,g))]:
        df=b.exact(s,pm)
        for ph,sl in periods_for(n).items():
            q=stats(df.iloc[sl])
            print(name,di,sd,ph,'AR SR MDD total',*[round(q[k],5) for k in ['ar','sharpe','mdd','total']])
    print('Signals change',list(zip(b.p.d[b.days[np.r_[True,np.diff(g['gate'])!=0]]],g['gate'][np.r_[True,np.diff(g['gate'])!=0]])))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('direction',nargs='?',choices=DIRS,default='AB_C');ap.add_argument('seed',nargs='?',type=int,default=17,choices=SEEDS)
    args=ap.parse_args()
    show(args.direction,args.seed)
