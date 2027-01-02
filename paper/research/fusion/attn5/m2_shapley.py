"""Exact Shapley decomposition around the pure M2 account, on seven non-model blocks.
Also calculate a six-block analysis conditional on the original dynamic target beta.
M2 scores, execution rules and optimization coefficients remain in every coalition.
"""
from m2_fit import OUT,D,R,env,torch,np,SEEDS,flush
from backtest import inputs
from bridge import write,ar,POOLS,pd,save
from itertools import permutations
import sys,time,math
names=['feedback','momentum','down','peer','activity','sign']
def decompose(k,V,players,tag):
    n=len(players)
    last=2**n-1
    changes=np.zeros((math.factorial(n),n))
    for i,order in enumerate(permutations(range(n))):
        now=0
        for j in order:
            nxt=now+2**j
            changes[i,j]=V[nxt]-V[now]
            now=nxt
    np.testing.assert_allclose(changes.sum(-1),V[last]-V[0],atol=1e-8)
    coeff=changes.mean(0)
    assert abs(coeff.sum()+V[0]-V[last])<1.e-8
    vals=[]
    for j,name in enumerate(players):
        v=sum((V[m|2**j]-V[m])/(n*math.comb(n-1,m.bit_count())) for m in range(last+1) if not (m&2**j))
        assert abs(v-coeff[j])<1.e-8
        vals.append(dict(pool=POOLS[k],module=name,base=V[0],full=V[last],average_gain_pp=coeff[j],
                     remove_one_pp=V[last]-V[last-2**j],added_first_pp=V[2**j]-V[0]))
    write(vals,OUT/f'{k}_{tag}.csv')
    print(tag,k,V[0],coeff,V[last],flush=True)
def run(k):
    b,_,parts,_=env.market(k,'strict')
    c,adj=inputs(k,b,parts)
    g=env.conditions(b)
    pm=b.param(g['gate'],12.)
    pm_1=b.param(1.,12.)
    flip=2*g['gate'][:,None]-1
    start=time.perf_counter()
    with np.load(R/f'{k}_M2.npz') as f:
        s=b.z(np.mean([f[str(sd)] for sd in SEEDS],axis=0))
        np.testing.assert_array_equal(f['signal'],b.p.d[b.days])
    V={}
    daily={}
    records=[]
    for i in range(32):
        sc=env.blend_rule(b,adj,s,-.25) if i&1 else s
        if i&2:sc=b.z(sc+.25*c['rawlag'])
        bg=(c['defence']+.5*c['long_down']) if i&4 else 0.
        if i&8:bg=bg+1.5*c['peer']
        if i&12:bg=b.z(bg)
        if i&28:sc=b.z(sc+bg+(.25*c['act'] if i&16 else 0.))
        if i==31:np.testing.assert_allclose(sc,env.corrected(c,b,s,adj,env.SPEC),atol=1e-12)
        for bit in [0,32,64,96]:
            mask=i+bit
            ret=b.fast(sc*flip if bit&32 else sc,pm if bit&64 else pm_1)[:,0]
            assert np.all(np.isfinite(ret))
            V[mask]=ar(ret)
            daily['mask'+str(mask)]=ret
            records.append(dict(pool=POOLS[k],mask=mask,**{name:int((mask>>j)&1) for j,name in enumerate(names+['beta'])},annual=V[mask]))
    with np.load(OUT/f'{k}_all.npz') as d:
        for mask,label in [(0,'direct'),(32,'switch'),(33,'add_fb'),(35,'add_mom'),(47,'no_act'),(55,'no_peer'),(59,'no_down'),(51,'no_background'),(61,'no_momentum'),(62,'no_feedback'),(63,'M2'),(31,'no_sign')]:
            np.testing.assert_allclose(daily['mask'+str(mask+64)],d[label],atol=1e-8,rtol=1e-8,err_msg=label)
        for m,l in [(31,'no_gate'),(63,'no_beta_switch')]:
            np.testing.assert_allclose(daily['mask'+str(m)],d[l],atol=1e-8,rtol=1e-8,err_msg=l)
    decompose(k,V,names+['beta'],'shapley')
    decompose(k,{j:V[j+64] for j in range(64)},names,'shapley6')
    write(records,OUT/f'{k}_coalitions.csv')
    save(OUT/f'{k}_coalitions.npz',trade=b.p.d[b.days+1],**daily)
    print('128 combinations',k,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for k in sys.argv[1] if len(sys.argv)>1 else 'ABC':
        run(k)
        flush()
