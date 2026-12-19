"""Phase 4 analysis-only revision regression tests. Synthetic data exclusively."""
from pathlib import Path
import json, gzip
import pandas as pd
import pytest
from research.common import sha
from research.phase4 import _write_json
from research.phase4_analysis import analyze, load_hashed, summary, DRY_HEADER, DRY_REASON

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tests/fixtures/phase4_dev_policy_daily.csv.gz'
EVAL_REFERENCE=ROOT/'tests/fixtures/phase4_eval_analysis_reference.json'

def materialize(tmp_path,mode='dev'):
    folder=tmp_path/'run';folder.mkdir(parents=True)
    with gzip.open(SOURCE,'rb') as inp:
        (folder/'policy_daily.csv').write_bytes(inp.read())
    (folder/'PHASE4_REPORT.md').write_text('synthetic fixture\n',encoding='utf-8')
    rec={'status':'PASS','mode':mode,'synthetic':True}
    rec['mode']=mode
    if mode=='evaluation':
        df=pd.read_csv(folder/'policy_daily.csv')
        df=pd.concat([df.assign(stream=str(s)) for s in range(5)],ignore_index=True)
        df.to_csv(folder/'policy_daily.csv',index=False)
        rec['daily_rows']=len(df);rec['expected_daily_rows']=len(df)
        rec['observed_trajectories']=len(df)//13
    _write_json(folder/'integrity.json',rec)
    _write_json(folder/'output_hashes.json',{'sha256':{name:sha(folder/name) for name in
        ('policy_daily.csv','PHASE4_REPORT.md','integrity.json')}})
    return folder

def fingerprint(folder):
    return {p.name:sha(p) for p in folder.iterdir() if p.is_file()}

def test_dev_dry_run_all_paths_and_run_immutable(tmp_path):
    folder=materialize(tmp_path)
    before=fingerprint(folder)
    obj=analyze(folder,ROOT/'PREREGISTRATION.md',dev_dry_run=True)
    assert fingerprint(folder)==before
    assert set(('primary','S1','S2','S3','S4','drift','sensitivity','variance_components'))<=obj.keys()
    assert obj['header']==DRY_HEADER
    assert obj['primary']['P1_adaptive_noninferiority_fixed100']['lower'] is None
    assert all(v['conclusion'] is None and v['reason']==DRY_REASON for v in obj['primary'].values())
    assert obj['sensitivity']['leave_one_stream_out']['P1']['reason']==DRY_REASON
    assert obj['sensitivity']['per_history']['expanded']['P2']['lower'] is None
    out=folder/'analysis_dev_dryrun'
    assert DRY_HEADER in (out/'PHASE4_REPORT.md').read_text(encoding='utf-8')
    assert 'established' not in (out/'estimands.json').read_text(encoding='utf-8')
    assert 'established' not in (out/'PHASE4_REPORT.md').read_text(encoding='utf-8')
    hashes=json.loads((out/'analysis_hashes.json').read_text(encoding='utf-8'))
    assert hashes['header']==DRY_HEADER
    assert all(sha(out/k)==v for k,v in hashes['sha256'].items())

def test_mode_separation(tmp_path):
    d=materialize(tmp_path/'d')
    with pytest.raises(ValueError,match='STOP'): analyze(d,ROOT/'PREREGISTRATION.md')
    e=materialize(tmp_path/'e',mode='evaluation')
    with pytest.raises(ValueError,match='STOP'): analyze(e,ROOT/'PREREGISTRATION.md',dev_dry_run=True)

def test_hash_and_prereg_guards(tmp_path):
    d=materialize(tmp_path)
    wrong=tmp_path/'wrong.md';wrong.write_text('wrong',encoding='utf-8')
    with pytest.raises(ValueError,match='STOP'):analyze(d,wrong,dev_dry_run=True)
    with (d/'policy_daily.csv').open('ab') as f:f.write(b'\n')
    with pytest.raises(ValueError,match='STOP'):analyze(d,ROOT/'PREREGISTRATION.md',dev_dry_run=True)

def test_eval_five_stream_estimands_unchanged(tmp_path):
    folder=materialize(tmp_path,mode='evaluation')
    data=pd.read_csv(folder/'policy_daily.csv')
    before=json.loads(EVAL_REFERENCE.read_text(encoding='utf-8'))
    after=summary(data)
    assert after==before
    before_hash=fingerprint(folder)
    result=analyze(folder,ROOT/'PREREGISTRATION.md')
    assert result==before
    assert fingerprint(folder)==before_hash
    assert (folder/'analysis'/'analysis_hashes.json').exists()

def test_evaluation_requires_exact_five_streams(tmp_path):
    folder=materialize(tmp_path)
    rec=json.loads((folder/'integrity.json').read_text(encoding='utf-8'));rec['mode']='evaluation'
    _write_json(folder/'integrity.json',rec)
    _write_json(folder/'output_hashes.json',{'sha256':{name:sha(folder/name) for name in
         ('policy_daily.csv','PHASE4_REPORT.md','integrity.json')}})
    with pytest.raises(ValueError,match='STOP'):analyze(folder,ROOT/'PREREGISTRATION.md')
