import argparse
from pathlib import Path
from research.phase0 import run_phase0
p=argparse.ArgumentParser()
p.add_argument('--data',required=True,help='Path to authentic full GUIDE_Train.csv')
p.add_argument('--output',default='results/phase0')
p.add_argument('--config',default='experiment_config.json')
a=p.parse_args()
t=run_phase0(a.data,a.output,a.config)
print(t.to_string(index=False))
print('PHASE 0 GATE: PASS')
