"""Additional fixed risk exposures for comparisons to archive rows only."""
from gate_live import *
# Common configurations. The first is chosen on the filtered annual comparison.
# The other two diagnose sensitivity to beta and signal intensity.
RISK={'higher':(1.5,18.,.018),'gtilt':(1.5,12.,.018),'highflat':(1.5,18.,.018),'risk2':(2.,24.,.009)}
def expanded(b,g,z,rule):
    hi,amp,pen=RISK[rule]
    a=g['gate'] if rule in ['higher','gtilt'] else np.ones(b.n)
    return z*(2.*a-1.)[:,None],b.param(hi*a,amp,gamma=pen)
