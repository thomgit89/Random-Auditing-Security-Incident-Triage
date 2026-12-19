"""Preregistered analysis of hashed Phase 4 output; explicit dev dry-run opt-in."""
import argparse
from research.phase4_analysis import analyze
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results/phase4')
    p.add_argument('--preregistration',default='PREREGISTRATION.md')
    p.add_argument('--dev-dry-run',action='store_true')
    p.add_argument('--output',default=None)
    a=p.parse_args()
    obj=analyze(a.results,a.preregistration,dev_dry_run=a.dev_dry_run,output=a.output)
    if a.dev_dry_run:
        print('DEV DRY-RUN — NOT EVIDENCE; analysis complete, inference unavailable')
    else:
        print('PHASE 4 ANALYSIS: COMPLETE; primary:',{k:v['conclusion'] for k,v in obj['primary'].items()})
