"""Phase 3 development-only; config validation precedes incident reads."""
import argparse
from research.phase3 import verify_config,run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--incidents',required=True)
    p.add_argument('--assignments',required=True)
    p.add_argument('--output',default='results/phase3')
    p.add_argument('--config',default='experiment_config.json')
    p.add_argument('--frozen',default='configuration/phase3_policies.json')
    p.add_argument('--synthetic-smoke',action='store_true')
    p.add_argument('--limit-configs',type=int,default=None,
        help='SYNTHETIC SMOKE ONLY; never use for GUIDE')
    args=p.parse_args()
    frozen=verify_config(args.frozen)
    result=run(args.incidents,args.assignments,args.output,args.config,frozen,
        synthetic=args.synthetic_smoke,limit_configs=args.limit_configs)
    print('PHASE 3 INTEGRITY:',result['status'])
