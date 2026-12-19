"""Synthetic-only end-to-end smoke utility (never accesses GUIDE)."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='phase2b_synthetic_') as tmp:
        directory=Path(tmp)
        rng=np.random.default_rng(4321)
        features=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']
        rows=[];assign=[]
        for i in range(3000):
            y=int(rng.random()<.4)
            rec=dict(incident_key=f'h{i}',org_key=('history_only' if i%3==0 else f'org{i%10}'),
                     ts=('2024-06-02' if i%2 else '2024-06-03'),y=y)
            for f in features:rec[f]=f'{f}_{(y*3+i%7)%8}'
            rows.append(rec)
        for day in pd.date_range('2024-06-04','2024-06-16'):
            for i in range(40):
                y=int(rng.random()<.4)
                key=f'd{day:%Y%m%d}-{i}'
                rec=dict(incident_key=key,org_key=f'org{i%10}',ts=day.strftime('%Y-%m-%d'),y=y)
                for f in features:rec[f]=f'{f}_{(y*3+i%7)%8}'
                if i%2:
                    rec['y']='POISON'
                    for f in features:rec[f]='POISON'
                rows.append(rec)
                assign.append(dict(incident_key=key,group='dev' if i%2==0 else 'eval_0'))
        inc=directory/'incidents.csv';ass=directory/'assignments.csv';out=directory/'phase2b'
        pd.DataFrame(rows).to_csv(inc,index=False)
        pd.DataFrame(assign).to_csv(ass,index=False)
        run=subprocess.run([sys.executable,str(ROOT/'RUN_PHASE2b.py'),
            '--incidents',str(inc),'--assignments',str(ass),'--output',str(out),
            '--synthetic-smoke'],cwd=ROOT,capture_output=True,text=True)
        assert run.returncode in (0,2),(run.stdout,run.stderr)
        assert (out/'output_hashes.json').exists(),run.stderr
        gate=json.loads((out/'gate.json').read_text(encoding='utf-8'))
        assert gate['observed_draws']==31
        quality=pd.read_csv(out/'dev_regime_quality.csv')
        daily=pd.read_csv(out/'dev_regime_daily.csv')
        assert len(quality)==31 and len(daily)==31*13
        assert 'prevalence' in daily
        manifests=(out/'training_key_hashes.jsonl').read_text(encoding='utf8').splitlines()
        assert len(manifests)==31


        from research import phase2 as p2
        ref=directory/'phase2_reference'
        phase1=directory/'phase1_metrics.csv'
        pd.DataFrame([dict(share=.2,analytic_width90=.2088,estimator='E2',W=1,target='T_last')]).to_csv(phase1,index=False)
        p2.run(inc,ass,phase1,ref,ROOT/'experiment_config.json')
        reference_quality=pd.read_csv(ref/'dev_regime_quality.csv')
        assert len(reference_quality)==42
        assert set(reference_quality.loc[reference_quality.regime=='R-coverage','level'])=={'0','25','50','75','100'}
        verify=subprocess.run([sys.executable,str(ROOT/'VERIFY_PHASE2_NO_COVERAGE.py'),
            '--incidents',str(inc),'--assignments',str(ass),
            '--phase2-reference',str(ref),'--output',str(out)],
            cwd=ROOT,capture_output=True,text=True)
        assert verify.returncode==0,(verify.stdout,verify.stderr)
        assert json.loads((out/'phase2_no_coverage_identity.json').read_text(encoding='utf8'))['status']=='PASS'
        assert 'phase2_no_coverage_identity.json' in json.loads((out/'output_hashes.json').read_text(encoding='utf8'))['sha256']
        runtime=time.perf_counter()-start
        print(json.dumps(dict(runtime_seconds=round(runtime,3),tests='synthetic end-to-end',
          regime_draws=len(quality),daily_rows=len(daily),manifests=len(manifests),
          exit_code=run.returncode,gate=gate['status'],phase2_no_coverage_identity='PASS')))


if __name__=='__main__':main()
