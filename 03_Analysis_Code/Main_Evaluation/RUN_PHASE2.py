"""Development-only Phase 2 runner. Does not execute Phase 3 or evaluation streams."""
import argparse,json,hashlib
from pathlib import Path
from research.phase2 import run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--incidents',required=True)
    p.add_argument('--assignments',required=True)
    p.add_argument('--phase1-metrics',default='results/phase1/dev_estimator_metrics.csv')
    p.add_argument('--output',default='results/phase2')
    p.add_argument('--config',default='experiment_config.json')
    args=p.parse_args()
    frozen=json.loads(Path('configuration/phase2_regimes.json').read_text())
    claimed=frozen.pop('configuration_sha256')
    actual=hashlib.sha256(json.dumps(frozen,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if claimed!=actual: raise SystemExit('Phase 2 frozen configuration hash mismatch; STOP')
    decision=run(args.incidents,args.assignments,args.phase1_metrics,args.output,args.config)
    print('PHASE 2 GATE:',decision['status'])
    if decision['status']!='PASS':raise SystemExit(2)
