"""Independent Phase 2 pre-run-rule rerun: only R-size and R-recency.

Never changes Phase 2 inputs or results. Compares every non-coverage numeric
column after identical CSV parsing, not merely aggregate gate outcomes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from research import phase2 as p2
from research.phase2b import output_hashes


def rerun(incidents_path,assignments_path,reference_dir,output,feature_config_path):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    reference_dir=Path(reference_dir)
    cfg=json.loads(Path(feature_config_path).read_text(encoding='utf-8'))
    assignments=pd.read_csv(assignments_path,usecols=['incident_key','group'],dtype=str)
    assignments=assignments.loc[assignments.group=='dev'].copy()
    devkeys=p2.validate_dev_only(assignments)

    H=set()
    for chunk in pd.read_csv(incidents_path,usecols=['org_key','ts'],chunksize=100000,dtype={'org_key':str}):
        days=pd.to_datetime(chunk.ts,utc=True).dt.strftime('%Y-%m-%d')
        H.update(chunk.loc[days.isin(p2.EVAL_DAYS),'org_key'].dropna().astype(str))
    incidents=p2.load_history_and_dev(incidents_path,devkeys,cfg['available_feature_columns'])
    only=[d for d in p2.definitions() if d['regime'] in ('R-size','R-recency')]
    with patch.object(p2,'definitions',return_value=only):
        quality,daily,_,_,_=p2.build_regimes(incidents,assignments,cfg,H)
    checks={}
    for name,current in (('dev_regime_quality.csv',quality),('dev_regime_daily.csv',daily)):
        ref=pd.read_csv(reference_dir/name)
        ref=ref.loc[ref.regime.isin(('R-size','R-recency'))].reset_index(drop=True)

        check_path=output/('phase2_no_coverage_'+name)
        current.to_csv(check_path,index=False,encoding='utf-8')
        observed=pd.read_csv(check_path)


        coverage_only=('n_cov','eligible_pool_size') if name=='dev_regime_quality.csv' else ()
        null_checks={col:bool(col in ref.columns and ref[col].isna().all())
                     for col in coverage_only}
        missing=[col for col in coverage_only if col not in ref.columns]
        nonnull=[col for col in coverage_only if col in ref.columns and not ref[col].isna().all()]
        if missing or nonnull:
            verdict='FAIL'
            error=f'Coverage-only reference columns missing={missing}, non-NaN={nonnull}'
            dropped=[]
        else:


            ref=ref.drop(columns=list(coverage_only))
            dropped=list(coverage_only)
            try:
                assert list(observed.columns)==list(ref.columns), (list(observed.columns),list(ref.columns))
                assert_frame_equal(observed,ref,check_exact=True,check_dtype=True)
                verdict='PASS';error=None
            except AssertionError as exc:
                verdict='FAIL';error=str(exc)
        checks[name]=dict(status=verdict,rows=len(observed),
                          numeric_columns=ref.select_dtypes(include='number').columns.tolist(),
                          dropped_reference_columns=dropped,
                          coverage_only_columns_all_nan=null_checks,
                          coverage_only_all_nan_assertion_passed=bool(all(null_checks.values())),
                          exact_all_remaining_columns=verdict=='PASS',error=error)
    status='PASS' if all(v['status']=='PASS' for v in checks.values()) else 'FAIL'
    document=dict(status=status,comparison='exact CSV-reparsed equality, every column, all R-size and R-recency rows',
                  phase2_scientific_gate='FAIL (unchanged)',files=checks)
    (output/'phase2_no_coverage_identity.json').write_text(
        json.dumps(document,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    if (output/'output_hashes.json').exists():output_hashes(output)
    return document


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--incidents',required=True)
    parser.add_argument('--assignments',required=True)
    parser.add_argument('--phase2-reference',default='results/phase2')
    parser.add_argument('--output',default='results/phase2b')
    parser.add_argument('--config',default='experiment_config.json')
    args=parser.parse_args()
    check=rerun(args.incidents,args.assignments,args.phase2_reference,args.output,args.config)
    print('PHASE 2 NO-COVERAGE IDENTITY:',check['status'])
    if check['status']!='PASS':raise SystemExit(2)
