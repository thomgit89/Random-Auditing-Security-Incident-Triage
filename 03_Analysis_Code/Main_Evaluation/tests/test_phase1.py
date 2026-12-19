import numpy as np
import pandas as pd
from research.phase1 import select_day,estimate,released_cohorts,analytic_interval

def test_exact_inclusion_probabilities():
    rows,_=select_day(np.linspace(0,1,1000),np.r_[np.ones(200),np.zeros(800)],.2,np.random.default_rng(7))
    df=pd.DataFrame(rows);a=df[df.stratum=='audit'];p=df[df.stratum=='priority']
    assert len(df)==80 and len(a)==16 and len(p)==64
    assert (p.pi==1).all()
    assert np.allclose(a.pi,16/(1000-80+16))

def test_e2_priority_census_and_weighting():
    f=pd.DataFrame([dict(stratum='priority',pi=1.,label=1,in_top=1),dict(stratum='audit',pi=.1,label=1,in_top=0)])
    assert np.isclose(estimate([f],'E2'),1/11)
    assert estimate([f],'E1')==0

def test_release_not_before_delay():
    f=pd.DataFrame([dict(stratum='priority',pi=1.,label=1,in_top=1)])
    c=[(0,f),(1,f),(2,f),(3,f)]
    assert released_cohorts(c,1,5)==[]
    assert len(released_cohorts(c,2,5))==1
    assert len(released_cohorts(c,4,2))==2

def test_daily_dominance_not_required_for_estimator():
    f=pd.DataFrame([dict(stratum='priority',pi=1.,label=1,in_top=1),dict(stratum='audit',pi=.5,label=0,in_top=0),dict(stratum='audit',pi=.5,label=1,in_top=1)])
    assert np.isfinite(estimate([f],'E2'))
    lo,hi=analytic_interval([f]);assert 0<=lo<=hi<=1

from research.phase1 import bootstrap_interval,bootstrap_interval_reference
import time

def test_e0_naive_reviewed_only():
    f=pd.DataFrame([dict(stratum='priority',pi=1.,label=1,in_top=1),dict(stratum='audit',pi=.1,label=1,in_top=0)])
    assert np.isclose(estimate([f],'E0'),.5)

def test_vectorized_bootstrap_reference_point_and_quantiles():
    f=pd.DataFrame([dict(stratum='priority',pi=1.,label=1,in_top=1)] + [dict(stratum='audit',pi=.2,label=i%3==0,in_top=i%4==0) for i in range(40)])
    assert abs(estimate([f],'E2')-estimate([f.copy()],'E2'))<1e-12
    fast=bootstrap_interval([f],B=2000,rng=np.random.default_rng(44))
    slow=bootstrap_interval_reference([f],B=2000,rng=np.random.default_rng(44))
    assert np.allclose(fast,slow,atol=.04)

def test_vectorized_full_trajectory_under_30_seconds():
    rng=np.random.default_rng(12)
    cohorts=[]
    for t in range(13):
        n=7500;b=600;a=120
        rows=pd.DataFrame(dict(stratum=np.r_[np.repeat('priority',b-a),np.repeat('audit',a)],pi=np.r_[np.ones(b-a),np.repeat(a/(n-b+a),a)],label=rng.binomial(1,.2,b),in_top=rng.binomial(1,.1,b)))
        cohorts.append((t,rows))
    start=time.perf_counter()
    for t in range(13):
        for W in (1,3,5):
            released=released_cohorts(cohorts,t,W)
            if released: bootstrap_interval(released,B=2000,rng=np.random.default_rng(t*10+W))
    assert time.perf_counter()-start<30

from research.phase1 import bootstrap_seed

def test_bootstrap_seed_deterministic_and_distinct():
    a=bootstrap_seed('short',.2,11,3,5,'bootstrap:E2')
    assert a==bootstrap_seed('short',.2,11,3,5,'bootstrap:E2')
    assert a!=bootstrap_seed('short',.2,11,3,5,'bootstrap:E0')
    assert a!=bootstrap_seed('expanded',.2,11,3,5,'bootstrap:E2')
