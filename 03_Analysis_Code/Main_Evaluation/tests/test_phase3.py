import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from research import phase1
from research.phase3 import (verify_config,definitions,decay_share,Controller,
     _special_select,select_best,read_safe_inputs,replay)
from research.replay import feature_matrix
from research.phase0 import EVAL_DAYS
from phase3_synthetic_smoke import fixture

ROOT=Path(__file__).resolve().parents[1]


def adaptive(signal='EWMA'):
    return dict(id='test',family='adaptive',tau=.35,kappa=2.,signal=signal,diagnostic=False)


def frame(labels):
    n=len(labels)
    return pd.DataFrame(dict(stratum=['audit']*n,pi=[.5]*n,label=labels,in_top=[1]*n))


def test_definition_counts_and_d1_hash():
    d=definitions()
    assert [sum(x['family']==f for x in d) for f in ('fixed','decay','adaptive','oracle')]==[5,48,48,2]
    cfg=verify_config(ROOT/'configuration/phase3_policies.json')
    assert cfg['undefined_signal']=='hold'


def test_config_tamper_stop(tmp_path):
    p=tmp_path/'bad.json'
    x=json.loads((ROOT/'configuration/phase3_policies.json').read_text())
    x['undefined_signal']='zero';p.write_text(json.dumps(x))
    with pytest.raises(ValueError,match='hash mismatch'):verify_config(p)


def test_decays_hand_calculated():
    assert decay_share(.5,4,'linear',0)==pytest.approx(.5)
    assert decay_share(.5,4,'linear',2)==pytest.approx(.3)
    assert decay_share(.5,4,'linear',4)==pytest.approx(.1)
    assert decay_share(.5,4,'linear',8)==pytest.approx(.1)
    assert decay_share(.5,2,'exponential',2)==pytest.approx(.1+.4/math.e)


def test_initial_undefined_e2_holds_and_ewma_uninitialized():
    c=Controller(adaptive())
    assert c.step(0,[])[0]==.5
    assert c.step(1,[])[0]==.5
    s,signal,defined,source=c.step(2,[(0,frame([0,0,0,0]))])
    assert s==.5 and not defined and math.isnan(signal)
    assert c.ewma is None and c.held==[2]


def test_middle_undefined_holds_state_and_resumes_with_cap():
    c=Controller(adaptive())
    c.step(0,[]);c.step(1,[])
    c.step(2,[(0,frame([1,0,0,0]))])
    old_state=c.ewma;old_share=c.previous
    share,_,defined,_=c.step(3,[(0,frame([1,0])),(1,frame([0,0]))])
    assert not defined and share==old_share and c.ewma==old_state
    share,signal,defined,_=c.step(4,[(0,frame([1,0])),(1,frame([0,0])),(2,frame([1,1,1]))])
    assert defined and c.ewma==pytest.approx(.5*1+.5*old_state)
    assert abs(share-old_share)<=.100000001
    assert c.held==[3]


def test_hold_count_matches_nonfinite_signal_days():
    c=Controller(adaptive('LCB'))
    cohorts=[]
    for t in range(6):
        if t==0:cohorts.append((0,frame([0,0])))
        elif t==1:cohorts.append((1,frame([0,0])))
        elif t==2:cohorts.append((2,frame([1,0])))
        elif t==3:cohorts.append((3,frame([0,0])))
        else:cohorts.append((t,frame([1,0])))
        s,_,defined,_=c.step(t,cohorts)
        assert .1<=s<=.5
    assert c.held==[2,3,5]
    assert len(c.held)==3


def test_oracle_undefined_holds():
    d=dict(adaptive('O1'),family='oracle')
    c=Controller(d)
    c.step(0,[],[]);c.step(1,[],[])
    s,_,defined,_=c.step(2,[],[(0,dict(recall=np.nan))])
    assert s==.5 and not defined and c.held==[2]


def test_fixed_extremes_are_exact():
    scores=np.linspace(.1,.9,80);labels=np.arange(80)%2
    for share in (0.,1.):
        rows,_=_special_select(scores,labels,share,np.random.default_rng(11))
        a=sum(r['stratum']=='audit' for r in rows)
        assert a==(0 if share==0 else len(rows))
        assert len(rows)==math.ceil(.08*80)


def test_selection_ties_mean_share_then_id():
    g=pd.DataFrame([dict(config_id='z',family='adaptive',J=.8,mean_share=.3),
        dict(config_id='b',family='adaptive',J=.8+1e-13,mean_share=.2),
        dict(config_id='a',family='adaptive',J=.8,mean_share=.2)])
    assert select_best(g,'adaptive')['config_id']=='a'


def test_poisoned_eval_features_labels_never_loaded(tmp_path):
    inc,ass=fixture(tmp_path,poison_eval=True)
    df,n=read_safe_inputs(inc,ass)
    assert len(df)==n+24*13
    assert not df.astype(str).apply(lambda c:c.str.contains('POISON').any()).any()


def test_fixed_share_synthetic_exact_original_phase1_reference(tmp_path,monkeypatch):


    inc,ass=fixture(tmp_path,poison_eval=False)
    monkeypatch.setattr(phase1,'SHARES',(.10,.20,.40))
    monkeypatch.setattr(phase1,'WINDOWS',(1,))
    monkeypatch.setattr(phase1,'BOOTSTRAPS',2)
    reference=tmp_path/'phase1';reference.mkdir()
    phase1.run_dev(inc,ass,reference,ROOT/'experiment_config.json')
    from VERIFY_PHASE3_PHASE1_IDENTITY import verify
    result=verify(inc,ass,reference,tmp_path/'verification',ROOT/'experiment_config.json',
                  ROOT/'configuration/phase3_policies.json')
    assert result['status']=='PASS',result['checks']
    assert result['checks']['dev_population_targets_EVALUATOR_ONLY.csv']['rows']==780
    assert result['checks']['dev_estimator_daily.csv']['rows']==660


def test_unreleased_poison_cohort_not_accessed():
    c=Controller(adaptive('E2'))
    c.step(0,[]);c.step(1,[])
    poisoned=frame([0,0]);poisoned['label']=['POISON','POISON']
    share,signal,defined,_=c.step(2,[(0,frame([1,0])),(1,poisoned)])
    assert defined and np.isfinite(signal) and .1<=share<=.5
    assert c.held==[]


def test_non_utf8_locale_written_as_utf8(tmp_path):
    import subprocess
    code=("from research.phase3 import _write_json;"
          "_write_json(r'"+str(tmp_path/'test.json')+"',{'text':'June 4–16'})")
    import os
    env=dict(os.environ,PYTHONIOENCODING='cp949',PYTHONUTF8='0')
    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,capture_output=True)
    assert result.returncode==0,result.stderr
    assert 'June 4–16' in (tmp_path/'test.json').read_text(encoding='utf-8')


def test_checkpoint_tamper_stops(tmp_path):
    from research.phase3 import run
    inc,ass=fixture(tmp_path)
    cfg=verify_config(ROOT/'configuration/phase3_policies.json')
    output=tmp_path/'out'
    run(inc,ass,output,ROOT/'experiment_config.json',cfg,synthetic=True,limit_configs=1)
    cp=output/'checkpoints'/'fixed_000.json'
    val=json.loads(cp.read_text(encoding='utf-8'))
    val['inputs']['incidents_sha256']='0'*64
    cp.write_text(json.dumps(val),encoding='utf-8')
    with pytest.raises(ValueError,match='checkpoint config mismatch'):
        run(inc,ass,output,ROOT/'experiment_config.json',cfg,synthetic=True,limit_configs=1)
