"""Complete synthetic Phase 4 development replay, deterministic restart and analysis fixture.

Every selected incident is synthetic; no GUIDE read and no evaluation-mode invocation.
"""
import json,sys,time,tempfile,hashlib,argparse,contextlib
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.phase3_synthetic_smoke import fixture
from research.phase4 import run,ARMS,CLASSIFIERS
from research.phase4_analysis import summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workdir",default=None,help="Optional persistent synthetic-only checkpoint workspace")
    args=parser.parse_args()
    t0=time.perf_counter()
    context=contextlib.nullcontext(args.workdir) if args.workdir else tempfile.TemporaryDirectory()
    with context as folder:
        d=Path(folder);d.mkdir(parents=True,exist_ok=True)
        inc,ass=fixture(d,n_history=40,n_dev=10,poison_eval=True)
        k=dict(incidents=inc,assignments=ass,output=d/'out',config=ROOT/'configuration/phase4_config.json',
            prereg=ROOT/'PREREGISTRATION.md',phase1=ROOT/'configuration/phase1_frozen.json',
            phase3=ROOT/'configuration/phase3_policies.json',selection=ROOT/'tests/phase4_selected_reference.json',
            feature_config=ROOT/'experiment_config.json',mode='dev',synthetic=True)
        result=run(**k)
        assert result['status']=='PASS'
        assert result['daily_rows']==14*3*2*10*13
        original={(d/'out'/k).name:(d/'out'/k).read_bytes() for k in ('policy_daily.csv','integrity.json','PHASE4_REPORT.md','output_hashes.json')}
        again=run(**k)
        assert again['status']=='PASS'
        assert original=={(d/'out'/k).name:(d/'out'/k).read_bytes() for k in original}
        data=pd.read_csv(d/'out/policy_daily.csv')

        generated=[]
        for s in range(5):
            block=data.copy();block['stream']=str(s)
            generated.append(block)
        est=summary(pd.concat(generated,ignore_index=True))
        from research.phase4 import _write_json
        _write_json(d/'synthetic_five_stream_estimands.json',est)
        assert len(est['S1']['frontier'])==7
        assert est['S3']['C5_max_abs']['SGD_original']['AUROC']==0.
        print(json.dumps(dict(status='PASS',runtime_seconds=round(time.perf_counter()-t0,3),
            arms=14,classifiers=3,rows=len(data),checkpoint_reused=14*3,
            synthetic_five_stream_analysis='PASS')))

if __name__=='__main__':main()
