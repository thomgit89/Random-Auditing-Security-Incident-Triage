from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from research.replay import select_review,topk_measure,row_metrics
from research.common import load_config

def test_selection_exact_budget_and_audit_support():
    p=np.linspace(.01,.99,100);rng=np.random.default_rng(44)
    s,prop,flags,k=select_review('priority_audit',p,.1,.2,rng)
    assert len(s)==k==10 and len(np.unique(s))==10
    assert flags.sum()==2 and np.all((prop>0)&(prop<=1))
    assert np.all(prop[flags==0]==1)

def test_review_random_has_correct_positive_propensity():
    s,p,a,k=select_review('random',np.zeros(31),.1,.2,np.random.default_rng(9))
    assert len(s)==k==4 and np.allclose(p,4/31) and a.sum()==4

def test_evaluation_budget_ceil_not_floor():
    y=np.r_[np.ones(2),np.zeros(27)];p=np.linspace(1,0,29)
    z=topk_measure(y,p,.1)
    assert z['n_review']==3 and z['topk_captured']==2 and z['n_positive']==2

def test_reviewed_population_recall_cannot_be_imputed_if_no_positive_review():
    y=np.array([1,0,0,0]);p=np.array([.9,.1,.2,.3]);a=row_metrics(y,p,np.array([1,2]),.25)
    assert np.isnan(a['reviewed_tpr_at_half']) and np.isnan(a['reviewed_minus_population_tpr'])

def test_no_label_features_and_frozen_family_definition():
    c=load_config(Path(__file__).resolve().parents[1]/'experiment_config.json')
    assert not set(c['available_feature_columns'])&set(c['never_use_as_predictors'])
    assert any(a['update']=='frozen' for a in c['arms'])
    assert 'IncidentGrade' not in c['available_feature_columns']

def test_fair_policy_budget_with_delay_unchanged():
    p=np.linspace(.001,.999,1000)
    for name in ['random','priority','uncertainty','priority_audit','uncertainty_audit']:
        idx,_,_,k=select_review(name,p,.08,.20,np.random.default_rng(11))
        assert k==len(idx)==80 and len(set(idx))==80
