"""Exact Phase 3 / Phase 4 SGD_original development replay identity."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from research.phase4 import _write_json


def verify(reference,candidate,output):
    reference=Path(reference);candidate=Path(candidate);output=Path(output)
    selected=json.loads((reference/'selected_policies.json').read_text(encoding='utf-8'))
    required=['fixed_000','fixed_010','fixed_020','fixed_040','fixed_100',
              selected['selections']['decay']['config_id'],selected['selections']['adaptive']['config_id'],
              'oracle_O1','oracle_O2']
    a=pd.read_csv(reference/'dev_policy_daily.csv')
    b=pd.read_csv(candidate/'policy_daily.csv')
    a=a[a.config_id.isin(required)].copy()
    b=b[(b.config_id.isin(required))&(b.classifier=='SGD_original')&(b.stream=='dev')].copy()
    keys=['config_id','history','seed','day']
    columns=list(a.columns)
    result=dict(status='FAIL',reference_rows=len(a),phase4_rows=len(b),checked_columns=columns,
                expected_rows=9*2*10*13,reason=None)
    try:
        if len(a)!=result['expected_rows'] or len(b)!=result['expected_rows']:
            raise AssertionError('missing trajectories')
        if any(c not in b.columns for c in columns):raise AssertionError('missing Phase 3 columns')
        a=a.sort_values(keys).reset_index(drop=True)
        b=b.sort_values(keys).reset_index(drop=True)[columns]
        pd.testing.assert_frame_equal(a,b,check_exact=True,check_dtype=True,
                                      check_like=False,check_names=True)
        result['status']='PASS'
    except Exception as e:result['reason']=str(e)
    _write_json(output/'phase4_phase3_identity.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase3-reference',default='results/phase3')
    p.add_argument('--phase4-dev',default='results/phase4_dev')
    p.add_argument('--output',default='results/phase4_dev')
    a=p.parse_args();out=verify(a.phase3_reference,a.phase4_dev,a.output)
    print('PHASE 4 / PHASE 3 IDENTITY:',out['status'])
    if out['status']!='PASS':raise SystemExit(2)
