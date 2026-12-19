"""Phase 2b: preregistered development-only small-N experiment."""
import argparse
from research.phase2b import verify_frozen,run

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--incidents',required=True)
    parser.add_argument('--assignments',required=True)
    parser.add_argument('--output',default='results/phase2b')
    parser.add_argument('--config',default='experiment_config.json')
    parser.add_argument('--frozen',default='configuration/phase2b_regimes.json')
    parser.add_argument('--synthetic-smoke',action='store_true',help='synthetic fixtures ONLY; bypasses GUIDE anchor count check')
    args=parser.parse_args()
    frozen=verify_frozen(args.frozen)
    decision,_=run(args.incidents,args.assignments,args.output,args.config,frozen,synthetic=args.synthetic_smoke)
    print('PHASE 2b GATE:',decision['status'])
    if decision['status']!='PASS':raise SystemExit(2)
