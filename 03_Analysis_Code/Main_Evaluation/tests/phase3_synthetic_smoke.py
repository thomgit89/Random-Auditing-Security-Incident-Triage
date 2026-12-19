"""Synthetic-only end-to-end, no GUIDE usage. Full config smoke optional."""
import json
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.phase0 import organization_bucket
from research.phase3 import verify_config,run


def fixture(directory,n_history=90,n_dev=24,poison_eval=True):
    r=np.random.default_rng(728)
    features=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']
    dev_org=next(f'org{k}' for k in range(10000) if organization_bucket(f'org{k}')==0)
    eval_org=next(f'org{k}' for k in range(10000) if organization_bucket(f'org{k}')==1)
    rows=[];assign=[]
    for i in range(n_history):
        y=(i//2)%2
        row=dict(incident_key=f'h{i}',org_key=dev_org,ts='2024-06-02' if i%2 else '2024-06-03',y=y)
        row.update({f:f'{f}_{(i+y*2)%8}' for f in features});rows.append(row)
        assign.append(dict(incident_key=f'h{i}',bucket=0))
    for t,d in enumerate(pd.date_range('2024-06-04','2024-06-16')):
        for i in range(n_dev):
            y=int((i+t)%3==0)
            row=dict(incident_key=f'd{t}_{i}',org_key=dev_org,ts=d.strftime('%Y-%m-%d'),y=y)
            row.update({f:f'{f}_{(i+y*2)%8}' for f in features});rows.append(row)
            assign.append(dict(incident_key=row['incident_key'],bucket=0))
        for i in range(3):
            row=dict(incident_key=f'e{t}_{i}',org_key=eval_org,ts=d.strftime('%Y-%m-%d'),
                     y='POISON' if poison_eval else i%2)
            row.update({f:'POISON' if poison_eval else f'{f}_{i%8}' for f in features})
            rows.append(row);assign.append(dict(incident_key=row['incident_key'],bucket=1))
    inc=directory/'incidents.csv';ass=directory/'assignments.csv'
    pd.DataFrame(rows).to_csv(inc,index=False);pd.DataFrame(assign).to_csv(ass,index=False)
    return inc,ass


def main():
    begin=time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);inc,ass=fixture(d)
        frozen=verify_config(ROOT/'configuration/phase3_policies.json')
        o=d/'phase3'
        first=run(inc,ass,o,ROOT/'experiment_config.json',frozen,synthetic=True,limit_configs=3)
        before=(o/'dev_policy_daily.csv').read_bytes()
        second=run(inc,ass,o,ROOT/'experiment_config.json',frozen,synthetic=True,limit_configs=3)
        assert (o/'dev_policy_daily.csv').read_bytes()==before
        assert second['checkpoint_arms_reused']==3
        assert first['status']=='PASS'
        print(json.dumps(dict(status='PASS',runtime_seconds=round(time.perf_counter()-begin,3),
           arms=3,rows=first['observed_daily_rows'],checkpoint_identity='PASS',
           checkpoint_reused=second['checkpoint_arms_reused'])))

if __name__=='__main__':main()
