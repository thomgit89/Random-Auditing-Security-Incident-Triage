"""Phase 4 security, integrity and synthetic regression tests. No GUIDE I/O."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t
from research.phase4 import (LOCK,ARMS,CLASSIFIERS,authorize,validate_invariants,
                             Controller,plan_definitions,verify_frozen,read_partition,
                             _truth,verify_sealed)
from research.phase4_analysis import tinterval,decision,summary
from research.phase3 import definitions

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'configuration/phase4_config.json'
SELECTION=json.loads((ROOT/'tests/phase4_selected_reference.json').read_text(encoding='utf-8'))


def test_phase4_frozen_preflight():
    c,_,_=verify_frozen(REF,ROOT/'PREREGISTRATION.md',ROOT/'configuration/phase1_frozen.json',
         ROOT/'configuration/phase3_policies.json',ROOT/'tests/phase4_selected_reference.json',ROOT/'experiment_config.json')
    assert c['preregistration_sha256']==LOCK
    assert len(ARMS)==14 and len(set(ARMS))==14
    assert len(plan_definitions(c,SELECTION))==14


def test_tamper_stop(tmp_path):
    data=json.loads(REF.read_text(encoding='utf-8'))
    data['NI_margin']=.02
    t=tmp_path/'bad.json';t.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError,match='STOP'):verify_sealed(t)


def test_authorization_guard():
    c=json.loads(REF.read_text(encoding='utf-8'))
    with pytest.raises(PermissionError,match='STOP'):authorize('evaluation',None,c)
    with pytest.raises(PermissionError,match='STOP'):authorize('evaluation','0'*64,c)
    authorize('evaluation',LOCK,c)
    with pytest.raises(PermissionError,match='STOP'):authorize('dev',LOCK,c)


def test_D1_hold_unchanged():
    d=next(q for q in definitions() if q['id']=='adaptive_EWMA_tau35_k2p0')
    control=Controller(d)
    assert control.step(0,[])[0]==.5
    assert control.step(1,[])[0]==.5
    assert control.step(2,[])[0]==.5 and control.ewma is None


def test_undefined_primary_metric_stop():
    assert math.isnan(_truth(np.zeros(15,dtype=int),np.linspace(.01,.99,15))['normalized'])


def test_five_stream_t_interval_handcomputed():
    values=np.array([.03,.02,.01,-.01,0.])
    r=tinterval(values)
    expected=float(student_t.ppf(.975,4)*np.std(values,ddof=1)/np.sqrt(5))
    assert r['estimate']==pytest.approx(.01)
    assert r['lower']==pytest.approx(.01-expected)
    assert r['upper']==pytest.approx(.01+expected)
    assert r['positive_streams']==3


def test_C5_perturbation_detected():

    rows=[];sigs={name:{} for name in ARMS}
    for name in ARMS:
        for t in range(13):
            key=('dev','SGD_original','short',11,t)
            sigs[name][key]='digest'
            rows.append(dict(config_id=name,family=('matched' if name in ('fixed-priority','frozen-priority','fixed-audit','frozen-audit','frozen-random') else ('oracle' if name.startswith('oracle') else ('adaptive' if name.startswith('adaptive') else ('decay' if name.startswith('decay') else 'fixed')))),diagnostic=name.startswith('oracle'),stream='dev',classifier='SGD_original',history='short',seed=11,
              day=f'2024-06-{4+t:02d}',t=t,signal_review_t=np.nan,
              true_recall_normalized=.5,true_recall_raw=.5,AUROC=.75,AP=.3,precision_at_k=.2,
              share=.2,n_audit=0 if name=='fixed_000' else (8 if name=='fixed_100' else 2),
              n_reviewed=8,held_signal=False))
    base=pd.DataFrame(rows)
    assert validate_invariants(base,sigs)['C5_ranking_invariant']=='PASS'
    changed=base.copy();idx=changed.index[changed.config_id=='frozen-audit'][0]
    changed.loc[idx,'AUROC']+=1e-9
    with pytest.raises(AssertionError,match='C5 AUROC'):validate_invariants(changed,sigs)


def test_perfect_NI_and_superiority_pass_fail():

    rows=[]
    for s in range(5):
        for t in range(13):
            rows.extend([dict(stream=str(s),classifier='SGD_original',history='short',seed=11,t=t,
                config_id='adaptive_EWMA_tau35_k2p0',true_recall_normalized=.60),
                dict(stream=str(s),classifier='SGD_original',history='short',seed=11,t=t,
                config_id='fixed_100',true_recall_normalized=.60)])
    d=pd.DataFrame(rows)
    assert decision(d,'adaptive_EWMA_tau35_k2p0','fixed_100',margin=.01)['conclusion']=='established'
    d.loc[d.config_id=='adaptive_EWMA_tau35_k2p0','true_recall_normalized']-=.02
    assert decision(d,'adaptive_EWMA_tau35_k2p0','fixed_100',margin=.01)['conclusion']=='not established'


def test_no_sensitive_eval_materialized(tmp_path):

    from tests.phase3_synthetic_smoke import fixture
    inc,ass=fixture(tmp_path,n_history=40,n_dev=10,poison_eval=True)
    data,n,stream=read_partition(inc,ass,'dev')
    assert stream==['dev']
    assert not (data.y.astype(str)=='POISON').any()
    assert not (data.DetectorId.astype(str)=='POISON').any()
    assert len(data)==40+130


def test_guard_before_incident_access(tmp_path):
    from research.phase4 import run
    impossible=tmp_path/'INCIDENTS_MUST_NEVER_BE_OPENED.csv.gz'
    with pytest.raises(PermissionError,match='STOP'):
        run(impossible,impossible,tmp_path/'out',ROOT/'configuration/phase4_config.json',
            ROOT/'PREREGISTRATION.md',ROOT/'configuration/phase1_frozen.json',
            ROOT/'configuration/phase3_policies.json',ROOT/'tests/phase4_selected_reference.json',
            ROOT/'experiment_config.json',mode='evaluation',authorize_evaluation='bad')
    assert not (tmp_path/'out').exists()


def test_future_poison_has_no_early_effect():

    from research.phase1 import estimate
    d=next(q for q in definitions() if q['id']=='adaptive_EWMA_tau35_k2p0')
    def cohort(label):
        return pd.DataFrame([dict(stratum='priority',label=label,pi=1.,in_top=1,
                                  score=.9,rank=1,index=0)])
    one=Controller(d);two=Controller(d)
    for c in (one,two):c.step(0,[]);c.step(1,[])
    rows1=[(0,cohort(0)),(1,cohort(0))]
    rows2=[(0,cohort(0)),(1,cohort(1))]
    assert one.step(2,rows1)[0]==two.step(2,rows2)[0]==.5
    assert one.ewma is None and two.ewma is None


def test_non_utf8_locale_writes(tmp_path):
    import os,subprocess,sys
    env=dict(os.environ,PYTHONUTF8='0',PYTHONIOENCODING='cp1252')
    target=tmp_path/'unicode.json'
    code='from research.phase4 import _write_json; _write_json('+repr(str(target))+',{"text":"June 4–16"})'
    p=__import__('subprocess').run([sys.executable,'-c',code],env=env,
              cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    assert p.returncode==0,p.stderr
    assert 'June 4–16' in target.read_text(encoding='utf-8')


def test_stream3_exclusion_only_June13():
    d=pd.DataFrame([dict(stream=str(s),t=t) for s in range(5) for t in range(13)])
    pred=~((d.stream=='3')&(d.t==9))
    assert pred.sum()==64
    assert d.loc[~pred,['stream','t']].iloc[0].to_dict()==dict(stream='3',t=9)
