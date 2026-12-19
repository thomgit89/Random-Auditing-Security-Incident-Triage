"""Synthetic-only checks; called by launcher before scientific work."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import run_revision as r
import monitoring_fix as mf

def test_positivity():
    frame=pd.DataFrame({'stratum':['priority','priority'],'pi':[1.,1.],'label':[1,0],'in_top':[1,1]})
    assert np.isnan(mf.estimate([frame],'E2'))
    assert all(np.isnan(mf.analytic_interval([frame],'E2')))
    assert mf.estimate([frame],'E0')==1.

def test_census_interval():
    frame=pd.DataFrame({'stratum':['audit']*4,'pi':[1.]*4,'label':[1,1,0,0],'in_top':[1,0,1,0]})
    e,lo,hi,exlo,exhi=r.interval(frame,True)
    assert np.allclose([e,lo,hi,exlo,exhi],[.5]*5)

def test_paired_streams():
    d=pd.DataFrame([dict(config_id=a,stream=str(s),history='short',seed=11,t=t,v=(s+t+int(a=='a'))) for s in range(5) for t in range(2) for a in ['a','b']])
    q=r.paired(d,'a','b','v');assert q['n_streams']==5 and q['mean']==1 and q['low']==1 and q['high']==1

def test_grid_unique():
    jobs=r.joblist(); assert len(jobs)==len({str(x) for x in jobs})==5300
