import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from research.phase2b import (verify_frozen,sampled_indices,gate,execute,
                               write_outputs,feasibility,SIZES,SEEDS,LADDER)
from research.phase2 import load_history_and_dev

ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'configuration/phase2b_regimes.json'


def quality_fixture(means):
    frozen=verify_frozen(FROZEN)
    return pd.DataFrame([dict(regime=d['regime'],level=d['level'],ladder_n=(d['size'] if d['regime']=='R-small' else d['expected_training_size']),
                              draw=d['draw'],status='OK',mean_auroc=means[d['size'] if d['regime']=='R-small' else d['expected_training_size']])
                         for d in frozen['definitions']])


def test_frozen_hash_and_definitions():
    obj=verify_frozen(FROZEN)
    assert len(obj['definitions'])==31
    assert [d['size'] for d in obj['definitions'][:25]]==[n for n in SIZES for _ in SEEDS]
    assert [d['seed'] for d in obj['definitions'][:25]]==list(SEEDS)*5
    assert len(obj['definitions'][25:])==6
    corrupted=json.loads(FROZEN.read_text(encoding='utf-8'))
    corrupted['definitions'][0]['size']=101
    temp=ROOT/'tests/_unused_frozen.json'
    try:
        temp.write_text(json.dumps(corrupted),encoding='utf-8')
        with pytest.raises(ValueError,match='hash mismatch'):verify_frozen(temp)
    finally:temp.unlink(missing_ok=True)


def test_small_sizes_reproducible():
    h=pd.DataFrame({'day':['2024-06-02']*2100,'incident_key':[str(i) for i in range(2100)]})
    for n in SIZES:
        for seed in SEEDS:
            d={'regime':'R-small','size':n,'seed':seed}
            i=sampled_indices(h,d)
            assert len(i)==n and len(set(i))==n
            assert np.array_equal(i,sampled_indices(h,d))


def test_gate_weak_draw_not_level_mean():
    means=dict(zip(LADDER,[.55,.59,.64,.70,.75,.79,.83]))
    q=quality_fixture(means)
    assert gate(q)['status']=='PASS'
    assert len(gate(q)['separated_interior_levels'])>=2
    means=dict(zip(LADDER,[.80,.81,.82,.83,.84,.85,.86]))
    q=quality_fixture(means)
    q.loc[(q.ladder_n==100)&(q.draw==0),'mean_auroc']=.2
    result=gate(q)
    assert result['status']=='FAIL'
    assert result['criteria']['weak_rsmall_level_mean_at_most_060'] is False


def test_gate_fails_on_no_ladder_gaps_and_missing_draw():
    q=quality_fixture(dict(zip(LADDER,[.5,.51,.52,.53,.54,.55,.56])))
    assert gate(q)['status']=='FAIL'
    assert gate(q)['criteria']['two_interior_levels_separated'] is False
    assert gate(q.iloc[:-1])['criteria']['all_draws_have_both_classes'] is False


def test_poison_evaluation_values_never_selected(tmp_path):
    p=tmp_path/'incident.csv'
    pd.DataFrame([{'incident_key':'h','org_key':'h','ts':'2024-06-02','y':'1','DetectorId':'a'},
      {'incident_key':'d','org_key':'d','ts':'2024-06-04','y':'0','DetectorId':'b'},
      {'incident_key':'e','org_key':'e','ts':'2024-06-04','y':'POISON','DetectorId':'POISON'}]).to_csv(p,index=False)
    selected=load_history_and_dev(p,{'d'},['DetectorId'])
    assert list(selected.incident_key)==['h','d']
    assert 'POISON' not in selected.to_numpy()


def test_stop_single_class_before_fit():
    h=pd.DataFrame([dict(incident_key=f'h{i}',org_key='o',ts='2024-06-02',y=0,
          DetectorId='x',AlertTitle='x',Category='x',EntityType='x',EvidenceRole='x') for i in range(2200)])
    dev=pd.DataFrame([dict(incident_key=f'd{day}-{i}',org_key='o',ts=day,y=i%2,
          DetectorId='x',AlertTitle='x',Category='x',EntityType='x',EvidenceRole='x')
          for day in pd.date_range('2024-06-04','2024-06-16').strftime('%Y-%m-%d') for i in range(10)])
    full=pd.concat([h,dev],ignore_index=True)
    assignments=pd.DataFrame({'incident_key':dev.incident_key,'group':'dev'})
    cfg=json.loads((ROOT/'experiment_config.json').read_text(encoding='utf8'))
    with pytest.raises(ValueError,match='STOP: .*lacks both classes'):
        execute(full,assignments,cfg,verify_frozen(FROZEN),synthetic=True)


def test_utf8_report_write_under_cp949(tmp_path,monkeypatch):

    original=Path.open
    def cp949_default(path,mode='r',buffering=-1,encoding=None,*args,**kwargs):
        if 'w' in mode and encoding is None:encoding='cp949'
        return original(path,mode,buffering,encoding,*args,**kwargs)
    monkeypatch.setattr(Path,'open',cp949_default)
    quality=pd.DataFrame([{'regime':'R-small','level':'100','ladder_n':100,'draw':0,
                           'mean_auroc':.5,'mean_normalized_recall_at_10':.2}])
    daily=pd.DataFrame([{'day':'2024-06-04','regime':'R-small','ladder_n':100,
                         'auroc':.6,'normalized_recall_at_10':.4,'prevalence':.3}])
    decision={'status':'FAIL','criteria':{'weak_rsmall_level_mean_at_most_060':True,
               'all_draws_have_both_classes':False},'separated_interior_levels':[],
              'ladder_monotone_nondecreasing':False}
    feas={'normalized_recall_level_mean_spread':.1,'auroc_level_mean_spread':.1}
    write_outputs(tmp_path,quality,daily,[],decision,feas,'hash')
    assert '≤' in (tmp_path/'PHASE2b_REPORT.md').read_text(encoding='utf-8')
    assert (tmp_path/'output_hashes.json').exists()


@pytest.fixture(scope='module')
def original_phase2_synthetic_reference(tmp_path_factory):
    """Full 42-definition original research.phase2.run, never GUIDE."""
    from research import phase2 as p2
    root=tmp_path_factory.mktemp('original_phase2_full_reference')
    rng=np.random.default_rng(1807)
    fields=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']
    rows=[]; assignments=[]
    for i in range(2200):
        y=i%2
        record=dict(incident_key=f'h{i}',org_key=('history_only' if i%3==0 else f'org{i%10}'),
                    ts='2024-06-02' if i%2 else '2024-06-03',y=y)
        record.update({f:f'{f}_{(i+y)%7}' for f in fields})
        rows.append(record)
    for day in pd.date_range('2024-06-04','2024-06-16'):
        for i in range(16):
            y=i%2
            key=f'd{day:%Y%m%d}-{i}'
            record=dict(incident_key=key,org_key=f'org{i%10}',ts=day.strftime('%Y-%m-%d'),y=y)
            record.update({f:f'{f}_{(i+y)%7}' for f in fields})
            if i%2:
                record['y']='POISON'
                record.update({f:'POISON' for f in fields})
            rows.append(record)
            assignments.append(dict(incident_key=key,group='dev' if i%2==0 else 'eval_0'))


        daily_start=len(rows)-16
        for i in range(0,16,4):
            rows[daily_start+i]['y']=1
    inc=root/'incidents.csv';ass=root/'assignments.csv'
    pd.DataFrame(rows).to_csv(inc,index=False)
    pd.DataFrame(assignments).to_csv(ass,index=False)
    phase1=root/'phase1_metrics.csv'
    pd.DataFrame([dict(share=.2,analytic_width90=.2088,estimator='E2',W=1,target='T_last')]).to_csv(phase1,index=False)
    ref=root/'reference'
    p2.run(inc,ass,phase1,ref,ROOT/'experiment_config.json')
    quality=pd.read_csv(ref/'dev_regime_quality.csv')
    assert len(quality)==42
    assert quality.loc[quality.regime.isin(('R-size','R-recency')),['n_cov','eligible_pool_size']].isna().all().all()
    return inc,ass,ref,root


def test_phase2_no_coverage_identity_from_original_full_run(original_phase2_synthetic_reference):
    from VERIFY_PHASE2_NO_COVERAGE import rerun
    inc,ass,ref,root=original_phase2_synthetic_reference
    result=rerun(inc,ass,ref,root/'identity_pass',ROOT/'experiment_config.json')
    assert result['status']=='PASS',result
    quality=result['files']['dev_regime_quality.csv']
    assert quality['dropped_reference_columns']==['n_cov','eligible_pool_size']
    assert quality['coverage_only_columns_all_nan']=={'n_cov':True,'eligible_pool_size':True}
    assert quality['coverage_only_all_nan_assertion_passed']
    assert result['files']['dev_regime_daily.csv']['dropped_reference_columns']==[]
    assert json.loads((root/'identity_pass'/'phase2_no_coverage_identity.json').read_text(encoding='utf-8'))['status']=='PASS'


def test_phase2_no_coverage_identity_detects_numeric_perturbation(original_phase2_synthetic_reference):
    from VERIFY_PHASE2_NO_COVERAGE import rerun
    inc,ass,ref,root=original_phase2_synthetic_reference
    corrupted=root/'corrupted_reference';corrupted.mkdir(exist_ok=True)
    quality=pd.read_csv(ref/'dev_regime_quality.csv')
    target=quality.index[quality.regime.eq('R-size')][0]
    quality.loc[target,'mean_auroc']+=0.001
    quality.to_csv(corrupted/'dev_regime_quality.csv',index=False)
    (corrupted/'dev_regime_daily.csv').write_bytes((ref/'dev_regime_daily.csv').read_bytes())
    result=rerun(inc,ass,corrupted,root/'identity_fail',ROOT/'experiment_config.json')
    assert result['status']=='FAIL'
    assert result['files']['dev_regime_quality.csv']['status']=='FAIL'
    assert result['files']['dev_regime_daily.csv']['status']=='PASS'


def test_gate_monotone_is_descriptive_not_criterion(tmp_path):
    monotone_means=dict(zip(LADDER,[.55,.59,.64,.70,.75,.79,.83]))
    dip_means=dict(zip(LADDER,[.55,.70,.62,.78,.73,.86,.90]))
    normal=gate(quality_fixture(monotone_means))
    dip=gate(quality_fixture(dip_means))
    assert normal['status']==dip['status']=='PASS'
    assert normal['ladder_monotone_nondecreasing'] is True
    assert dip['ladder_monotone_nondecreasing'] is False
    assert normal['criteria'].keys()==dip['criteria'].keys()

    report_decision=dip
    q=quality_fixture(dip_means)
    d=pd.DataFrame([dict(day='2024-06-04',regime='R-small',ladder_n=100,auroc=.5,
                         normalized_recall_at_10=.5)])
    f={'normalized_recall_level_mean_spread':.1,'auroc_level_mean_spread':.2}
    write_outputs(tmp_path,q,d,[],report_decision,f,'synthetic-hash')
    saved=json.loads((tmp_path/'gate.json').read_text(encoding='utf-8'))
    assert saved['ladder_monotone_nondecreasing'] is False
    assert 'Ladder monotone nondecreasing (descriptive, not gate): False' in (tmp_path/'PHASE2b_REPORT.md').read_text(encoding='utf-8')


def test_phase2_no_coverage_identity_rejects_nonnull_coverage_columns(original_phase2_synthetic_reference):
    from VERIFY_PHASE2_NO_COVERAGE import rerun
    inc,ass,ref,root=original_phase2_synthetic_reference
    corrupted=root/'invalid_coverage_reference';corrupted.mkdir(exist_ok=True)
    quality=pd.read_csv(ref/'dev_regime_quality.csv')
    target=quality.index[quality.regime.eq('R-size')][0]
    quality.loc[target,'n_cov']=123
    quality.to_csv(corrupted/'dev_regime_quality.csv',index=False)
    (corrupted/'dev_regime_daily.csv').write_bytes((ref/'dev_regime_daily.csv').read_bytes())
    result=rerun(inc,ass,corrupted,root/'non_null_fail',ROOT/'experiment_config.json')
    assert result['status']=='FAIL'
    check=result['files']['dev_regime_quality.csv']
    assert check['status']=='FAIL'
    assert check['coverage_only_columns_all_nan']['n_cov'] is False
    assert check['dropped_reference_columns']==[]
