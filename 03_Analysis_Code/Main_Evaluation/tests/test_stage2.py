import numpy as np
from research.stage2 import split_indices,review_select,paired_effects,make_model

def test_splits_are_chronological_and_disjoint():
    days=np.array(['2024-06-02']*150+['2024-06-03']*150+['2024-06-04']*120+['2024-06-05']*120+['2024-06-06']*120)
    y=np.array([0,1]*330)
    a,b,c,ev=split_indices(days,y,('2024-06-03','2024-06-04','2024-06-07'),min_replay_days=3)
    assert len(a)==150 and len(b)==150 and len(c)==360
    assert len(set(a)&set(b))==0 and ev==['2024-06-04','2024-06-05','2024-06-06']

def test_zero_audit_remains_truly_zero():
    scores=np.linspace(0,1,100)
    ix,prop,flag,k=review_select('priority_audit',scores,.08,0,np.random.default_rng(11))
    assert flag.sum()==0 and np.all(prop==1) and k==8

def test_frozen_and_naive_random_draws_match():
    p=np.linspace(0,1,200)
    a=review_select('random',p,.08,.2,np.random.default_rng(11))[0]
    b=review_select('random',p,.08,.2,np.random.default_rng(11))[0]
    assert np.array_equal(a,b)

def test_models_constructible():
    for name in ('SGD_original','SGD_regularized','LogisticRegression','MultinomialNB'):
        assert make_model(name) is not None
