"""Guard for design-based E2/E3 use. Original source retained for provenance.
Use these wrappers for future applications; each released cohort must have
positive sampling support outside its priority census.
"""
import numpy as np
from research import phase1

def supported(days):
    return bool(days) and all((f.stratum=='audit').any() for f in days)

def estimate(days,method='E2',**kwargs):
    if method in ('E1','E2','E3') and not supported(days):return np.nan
    return phase1.estimate(days,method,**kwargs)

def analytic_interval(days,method='E2',**kwargs):
    if method in ('E1','E2','E3') and not supported(days):return np.nan,np.nan
    return phase1.analytic_interval(days,method,**kwargs)

def bootstrap_interval(days,method='E2',**kwargs):
    if method in ('E1','E2','E3') and not supported(days):return np.nan,np.nan
    return phase1.bootstrap_interval(days,method,**kwargs)
