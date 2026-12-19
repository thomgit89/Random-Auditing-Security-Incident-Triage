"""Subprocess smoke test of the actual Phase 1 command-line entry point.

Synthetic data only. Small parameter grid is injected in the child process
without changing production constants or Phase 0 files.
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from research.phase0 import organization_bucket, EVAL_DAYS


def test_phase1_cli_end_to_end(tmp_path):
    root=Path(__file__).resolve().parents[1]
    org='synthetic-dev-org'
    while organization_bucket(org)!=0:
        org+='x'
    rng=np.random.default_rng(33)
    days=['2024-06-01','2024-06-02','2024-06-03',*EVAL_DAYS]
    rows=[]
    for day in days:
        for j in range(30):
            rows.append(dict(incident_key=f'{day}-{j}',org_key=org,
                ts=f'{day}T12:00:00Z',y=int(j%4==0),
                **{c:f'v{(j+z)%4}' for z,c in enumerate(json.loads((root/'experiment_config.json').read_text())['available_feature_columns'])}))
    frame=pd.DataFrame(rows)
    incident=tmp_path/'incidents.csv.gz';frame.to_csv(incident,index=False,compression='gzip')
    assignment=tmp_path/'assignments.csv';frame[['incident_key']].assign(bucket=0).to_csv(assignment,index=False)
    out=tmp_path/'results'/'phase1'
    script=("import sys,runpy; import research.phase1 as p;"
            "p.SHARES=(0.2,);p.SEEDS=(11,);p.WINDOWS=(1,);p.BOOTSTRAPS=30;"
            "sys.argv=['RUN_PHASE1.py','--incidents',sys.argv[1],"
            "'--assignments',sys.argv[2],'--output',sys.argv[3],"
            "'--config',sys.argv[4]];"
            "runpy.run_path('RUN_PHASE1.py',run_name='__main__')")
    completed=subprocess.run([sys.executable,'-c',script,str(incident),str(assignment),str(out),str(root/'experiment_config.json')],cwd=root,capture_output=True,text=True,timeout=90)
    assert completed.returncode==0,completed.stdout+'\n'+completed.stderr
    assert (out/'phase1_gate.json').is_file()
    assert (out/'dev_estimator_metrics.csv').is_file()
    gate=json.loads((out/'phase1_gate.json').read_text())
    assert gate['status'] in ('BLOCKED','FROZEN')
    daily=pd.read_csv(out/'dev_estimator_daily.csv')
    assert {'released_first_day','released_last_day','n_audit','n_audit_positives','low_audit_positives'}.issubset(daily.columns)
    assert 'model_version_day' not in daily.columns
