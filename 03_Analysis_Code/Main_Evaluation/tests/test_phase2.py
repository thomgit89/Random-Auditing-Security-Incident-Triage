import numpy as np
import pandas as pd
import pytest
from research.phase2 import coverage_bucket,select_training,definitions,validate_dev_only,gate,training_manifest

def history():
    n=120
    return pd.DataFrame({'incident_key':[f'k{i}' for i in range(n)],'org_key':[f'org{i%12}' for i in range(n)],'day':['2024-06-02']*80+['2024-06-03']*40,'y':[i%2 for i in range(n)]})

def test_subset_reproducibility():
    f=history();d={'regime':'R-size','fraction':.25,'seed':23}
    a=select_training(f,d);b=select_training(f,d)
    assert np.array_equal(a,b)
    assert training_manifest(f,a)==training_manifest(f,b)
    assert len(a)==30

def test_coverage_filter_and_identical_sizes():
    from research.phase2 import coverage_eligible_indices,coverage_pool_sizes
    f=history(); H={'org0','org1','org2'}
    pools=coverage_pool_sizes(f,H); n_cov=min(10,min(pools.values()))
    assert n_cov>0
    for c in (0,25,50,75,100):
        ix=select_training(f,{'regime':'R-coverage','level':str(c),'seed':11},H,n_cov)
        assert len(ix)==n_cov
        assert all(x not in H or coverage_bucket(x)<c for x in f.org_key.iloc[ix])
    zero=coverage_eligible_indices(f,H,0)
    assert not set(f.org_key.iloc[zero]).intersection(H)
    full=coverage_eligible_indices(f,H,100)
    assert len(full)==len(f)


def test_recency_only_june3():
    f=history();ix=select_training(f,{'regime':'R-recency','level':'june3_only','seed':11})
    assert len(ix)==40 and (f.day.iloc[ix]=='2024-06-03').all()

def test_no_eval_stream_access():
    assignments=pd.DataFrame({'incident_key':['a','b','c'],'group':['dev','0','4']})
    assert validate_dev_only(assignments)=={'a'}
    assert len(definitions())==42

def test_gate_rejects_insufficient_levels():
    f=pd.DataFrame([{'status':'OK','regime':'R-size','level':'100','mean_auroc':.75,'mean_normalized_recall_at_10':.3,'seed':11,'training_size':100}])
    assert gate(f)['status']=='FAIL'

def test_no_eval_labels_materialized(tmp_path):
    from research.phase2 import load_history_and_dev
    import csv
    path=tmp_path/'incidents.csv'
    pd.DataFrame([
        {'incident_key':'h','org_key':'horg','ts':'2024-06-02','y':'1','feature':'x'},
        {'incident_key':'d','org_key':'dorg','ts':'2024-06-04','y':'1','feature':'x'},
        {'incident_key':'e','org_key':'eorg','ts':'2024-06-04','y':'POISON','feature':'POISON'}
    ]).to_csv(path,index=False)
    selected=load_history_and_dev(path,{'d'},['feature'])
    assert set(selected.incident_key)=={'h','d'}
    assert 'POISON' not in selected.to_numpy()
