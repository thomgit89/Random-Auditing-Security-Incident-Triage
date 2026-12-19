from research.phase1 import run_dev, SHARES, SEEDS, WINDOWS, BOOTSTRAPS
import argparse
p=argparse.ArgumentParser()
p.add_argument('--incidents',required=True)
p.add_argument('--assignments',required=True)
p.add_argument('--output',default='results/phase1')
p.add_argument('--config',default='experiment_config.json')
p.add_argument('--sanity-only',action='store_true')
args=p.parse_args()
if not args.sanity_only:

    trajectories=2*len(SHARES)*len(SEEDS)
    draws=trajectories*11*len(WINDOWS)*2*BOOTSTRAPS
    print(f'Planned workload: {trajectories} development trajectories, ~{draws:,} bootstrap-day draws.')
    import time, numpy as np, pandas as pd
    from research.phase1 import bootstrap_interval
    rng=np.random.default_rng(123)
    b=600;audit=120;n=7500
    sample=pd.DataFrame({'stratum':['priority']*(b-audit)+['audit']*audit,
        'pi':np.r_[np.ones(b-audit),np.full(audit,audit/(n-b+audit))],
        'label':rng.binomial(1,.2,b),'in_top':rng.binomial(1,.1,b)})
    start=time.perf_counter()
    for j in range(3):bootstrap_interval([sample]*3,B=BOOTSTRAPS,rng=np.random.default_rng(j))
    secs=(time.perf_counter()-start)/3
    estimate_seconds=trajectories*11*len(WINDOWS)*2*secs
    print(f'Estimated bootstrap-only runtime: {estimate_seconds/60:.1f} minutes (local microbenchmark; excludes data loading, fitting, replay and CSV writes).',flush=True)
print(run_dev(args.incidents,args.assignments,args.output,args.config,args.sanity_only))
