"""Regression checks that protect the observational GUIDE temporal amendment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.replay import get_splits
from research.common import load_config

ROOT=Path(__file__).resolve().parents[1]

def test_amendment_fixed_from_timestamp_distribution():
    cfg=load_config(ROOT/'experiment_config.json')
    t=cfg['temporal_protocol']
    assert t['status']=='EXPLORATORY_POST_INGESTION_PROTOCOL_AMENDMENT'
    assert (t['warmup_end_exclusive'],t['development_end_exclusive'],t['replay_end_exclusive'])==('2024-06-03','2024-06-04','2024-06-17')
    assert cfg['delays_in_replay_periods']==[0,1,3]
    assert len(cfg['arms'])*len(cfg['seeds'])*len(cfg['delays_in_replay_periods'])==63

def test_thin_day_is_rejected_not_silently_dropped():
    cfg=load_config(ROOT/'experiment_config.json')
    d=pd.DataFrame({'ts':['2024-05-20T01:00:00Z','2024-06-03T01:00:00Z','2024-06-04T01:00:00Z']})
    try: get_splits(d,cfg)
    except RuntimeError as e: assert 'Insufficient incidents' in str(e)
    else: raise AssertionError('thin evaluation day was permitted')

def test_calendar_day_excludes_partial_final_day():
    cfg=load_config(ROOT/'experiment_config.json')
    rows=[{'ts':'2024-05-22T12:00:00Z'}]*101 + [{'ts':'2024-06-03T12:00:00Z'}]*101
    for j in range(13):rows += [{'ts':str(pd.Timestamp('2024-06-04',tz='UTC')+pd.Timedelta(days=j))}]*101
    rows += [{'ts':'2024-06-17T12:00:00Z'}]*150
    df=pd.DataFrame(rows)
    warm,dev,replay=get_splits(df,cfg)
    assert len(replay)==13 and replay[0]=='2024-06-04' and replay[-1]=='2024-06-16'
    assert '2024-06-17' not in set(replay)
    assert dev.tolist()==['2024-06-03']
