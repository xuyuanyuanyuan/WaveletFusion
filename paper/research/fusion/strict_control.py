"""Scoring additions for same original risk optimizer. Factorized time/shape and stock context effects."""
from gate_live import *
from scipy.signal import lfilter
def strict_scores(b,c,s):
    z=b.z
    # Late target and factor magnitudes do not use future information.
    down=z(c['defence']+c['long_down']);gap=z(c['beta240']-c['beta60'])
    tier=z(s+z(c['peer']+c['long_down'])+.5*c['act'])
    mixed=z(s+down+gap)
    active=z(s+c['response']+gap)
    return {'tier':tier,'gap':mixed,'active':active}
def shape(b,z,how):
    if how in ('tier','raw_tier'):
        if how=='tier':z=b.z(z+.7*(b.common[:,None]-1.)*b.z(b.beta))
        v=b.z(z.clip(0.)**3);q=1./3.
        u=lfilter([q],[1.,q-1.],v,axis=0,zi=(1.-q)*v[:1])[0]
        return b.z(u)
    if how in ('gap','active','raw_gap'):
        n=(b.v.sum(1)*.05).astype(int)
        y=np.sort(np.where(b.v,-z,np.inf),axis=1)[np.arange(len(z)),n]
        return b.z((z+y[:,None]).clip(0.))
    if how=='plain':return z
    raise ValueError(how)
def rule_list(b,c,z):
    v=strict_scores(b,c,z)
    return dict(tier=shape(b,v['tier'],'tier'),gap=shape(b,v['gap'],'gap'),active=shape(b,v['active'],'active'),
        raw_tier=shape(b,z,'tier'),raw_gap=shape(b,z,'gap'))
