"""Phase 4 guarded CLI. No evaluation access without exact preregistration token."""
import argparse
from research.phase4 import run,LOCK

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['dev','evaluation'],required=True)
    p.add_argument('--authorize-evaluation',default=None)
    p.add_argument('--incidents',required=True)
    p.add_argument('--assignments',required=True)
    p.add_argument('--output',default='results/phase4')
    p.add_argument('--config',default='configuration/phase4_config.json')
    p.add_argument('--preregistration',default='PREREGISTRATION.md')
    p.add_argument('--phase1-frozen',default='configuration/phase1_frozen.json')
    p.add_argument('--phase3-frozen',default='configuration/phase3_policies.json')
    p.add_argument('--selected',default='results/phase3/selected_policies.json')
    p.add_argument('--features',default='experiment_config.json')
    p.add_argument('--synthetic-smoke',action='store_true')
    a=p.parse_args()
    output=run(a.incidents,a.assignments,a.output,a.config,a.preregistration,a.phase1_frozen,
               a.phase3_frozen,a.selected,a.features,mode=a.mode,
               authorize_evaluation=a.authorize_evaluation,synthetic=a.synthetic_smoke)
    print('PHASE 4 INTEGRITY:',output['status'])
