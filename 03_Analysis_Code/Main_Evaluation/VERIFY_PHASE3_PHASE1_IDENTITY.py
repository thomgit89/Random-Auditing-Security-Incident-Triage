"""Reproduce Phase 1 fixed-share replay with identical dev-target and E2 fields.

Read-only reference: accepted results/phase1 files. New artifacts go ONLY to output.
"""
import argparse
from pathlib import Path
import pandas as pd
from io import StringIO
from pandas.testing import assert_frame_equal
from research.phase3 import verify_config,read_safe_inputs,replay,FEATURES
from research.replay import feature_matrix
from research.phase1 import SEEDS


def verify(incidents,assignments,phase1_reference,output,config,frozen):
    import json
    from research.common import sha
    from research.phase3 import _write_json
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    frozen=verify_config(frozen)
    cfg=json.loads(Path(config).read_text(encoding='utf-8'))
    if cfg['available_feature_columns']!=FEATURES or cfg['n_hash_features']!=frozen['n_hash_features']:
        raise ValueError('STOP: feature config mismatch')
    data,dev_start=read_safe_inputs(incidents,assignments)
    X=feature_matrix(data,FEATURES,frozen['n_hash_features'])
    y=data.y.to_numpy(int);day=data.day.to_numpy(str)
    targets=[];e2=[]
    for share in (.10,.20,.40):
        definition=dict(id='identity',family='fixed',share=share,diagnostic=False)
        for history in ('short','expanded'):
            for seed in SEEDS:
                _,e,t,_=replay(X,y,day,dev_start,definition,history,seed)
                targets.extend(t);e2.extend(e)
    reference=Path(phase1_reference)
    checks={}
    for filename,new,cols in (
       ('dev_population_targets_EVALUATOR_ONLY.csv',pd.DataFrame(targets),
        ['history','share','seed','day','recall','precision','normalized','positives','k','n']),
       ('dev_estimator_daily.csv',pd.DataFrame(e2),
        ['history','share','seed','day','W','estimator','estimate','analytic_low','analytic_high',
         'released_first_day','released_last_day','n_audit','n_audit_positives'])):

        buffer=StringIO()
        new.to_csv(buffer,index=False)
        new=pd.read_csv(StringIO(buffer.getvalue()))
        ref=pd.read_csv(reference/filename)
        ref=ref[ref.share.isin([.10,.20,.40])]
        if filename=='dev_estimator_daily.csv':ref=ref[(ref.W==1)&(ref.estimator=='E2')]
        key=['history','share','seed','day']
        lhs=ref[cols].sort_values(key).reset_index(drop=True)
        rhs=new[cols].sort_values(key).reset_index(drop=True)
        try:
            assert_frame_equal(lhs,rhs,check_exact=True,check_dtype=True)
            checks[filename]=dict(status='PASS',rows=len(lhs),columns_compared=cols)
        except (AssertionError,KeyError) as exc:
            checks[filename]=dict(status='FAIL',error=str(exc)[:3000])
    status='PASS' if all(x['status']=='PASS' for x in checks.values()) else 'FAIL'
    result=dict(status=status,reference_dir=str(reference),checks=checks,
        reference_hashes={p:sha(reference/p) for p in ('dev_population_targets_EVALUATOR_ONLY.csv','dev_estimator_daily.csv')})
    _write_json(out/'phase3_phase1_fixed_share_identity.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--incidents',required=True)
    p.add_argument('--assignments',required=True)
    p.add_argument('--phase1-reference',default='results/phase1')
    p.add_argument('--output',default='results/phase3')
    p.add_argument('--config',default='experiment_config.json')
    p.add_argument('--frozen',default='configuration/phase3_policies.json')
    a=p.parse_args()
    result=verify(a.incidents,a.assignments,a.phase1_reference,a.output,a.config,a.frozen)
    print('PHASE 3 / PHASE 1 FIXED-SHARE IDENTITY:',result['status'])
    if result['status']!='PASS':raise SystemExit(2)
