"""Audit and reconstruct earliest evidence row per sampled GUIDE incident.

This creates a bounded reproducible *sample* of the publicly released, analyst-labeled
GUIDE incidents. It does NOT reconstruct unlabeled operational alerts or label times.
"""
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
from research.common import dump,sha
import json, time

REQUIRED=['OrgId','IncidentId','Timestamp','IncidentGrade']
VALID={'TruePositive','FalsePositive','BenignPositive'}


def prepare(source, cache, config, smoke=False, source_sha256=None, progress=print):
    source=Path(source);cache=Path(cache)
    if not source.exists(): raise FileNotFoundError('Authentic GUIDE_Train.csv is required: '+str(source))
    cache.parent.mkdir(parents=True,exist_ok=True)
    header=pd.read_csv(source,nrows=0).columns.tolist()
    missing=set(REQUIRED)-set(header)
    if missing: raise ValueError('GUIDE lacks required columns: '+str(sorted(missing)))
    features=list(config['available_feature_columns'])
    absent=[s for s in features if s not in header]
    if absent: raise ValueError('Strict baseline features missing (no silent substitution): '+str(absent))
    if set(features)&set(config['never_use_as_predictors']): raise ValueError('Feature leakage allowlist conflict')
    cx=sqlite3.connect(cache)
    cx.execute('PRAGMA synchronous=FULL')
    cx.execute('CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, signature TEXT, completed INTEGER, stats TEXT)')
    signature=json.dumps({'source_sha256':source_sha256,'config':config},sort_keys=True)
    saved=cx.execute('SELECT signature,completed,stats FROM progress WHERE id=1').fetchone()
    if saved and saved[0]!=signature:raise RuntimeError('Ingestion checkpoint mismatch; preserve the database.')
    names=['incident_key','org_key','ts','grade','conflict']+features
    cx.execute('CREATE TABLE IF NOT EXISTS incidents (incident_key TEXT PRIMARY KEY,org_key TEXT,ts TEXT,grade TEXT,conflict INTEGER,'+','.join('"'+n+'" TEXT' for n in features)+')')
    cols=REQUIRED+features
    stats=dict(total_evidence_rows=0,hash_sampled_rows=0,invalid_labels=0,invalid_timestamp=0,within_chunk_label_conflicts=0,required_columns=REQUIRED,feature_allowlist=features,source_sha256=source_sha256 if source_sha256 is not None else sha(source),sampling_method='pandas hash_pandas_object on OrgId|IncidentId, modulus '+str(config['incident_hash_modulo']))
    where='incident_key,org_key,ts,grade,conflict,'+','.join('"'+n+'"' for n in features)
    placeholders=','.join('?' for _ in names)
    change=lambda n:('CASE WHEN excluded.ts < incidents.ts THEN excluded."'+n+'" ELSE incidents."'+n+'" END')
    update=['conflict=MAX(incidents.conflict,excluded.conflict,CASE WHEN excluded.grade <> incidents.grade THEN 1 ELSE 0 END)', 'ts=MIN(incidents.ts,excluded.ts)', 'grade='+change('grade')]
    update += ['"'+n+'"='+change(n) for n in features]
    sql='INSERT INTO incidents('+where+') VALUES ('+placeholders+') ON CONFLICT(incident_key) DO UPDATE SET '+','.join(update)
    stats['missing_identifier_rows']=0
    done=0
    if saved:done=int(saved[1]);stats=json.loads(saved[2])
    start=time.monotonic()
    for chunk_id,chunk in enumerate(pd.read_csv(source,usecols=cols,dtype='string',chunksize=int(config['csv_chunksize']),low_memory=False),1):
        if chunk_id<=done:continue
        stats['total_evidence_rows']+=len(chunk)
        chunk['incident_key']=chunk.OrgId.fillna('')+'|'+chunk.IncidentId.fillna('')
        keep=(pd.util.hash_pandas_object(chunk['incident_key'],index=False).to_numpy(dtype='uint64') % np.uint64(config['incident_hash_modulo']))==0
        chunk=chunk.loc[keep].copy();stats['hash_sampled_rows']+=len(chunk)
        chunk['Timestamp']=pd.to_datetime(chunk.Timestamp,errors='coerce',utc=True)
        stats['invalid_timestamp']+=int(chunk.Timestamp.isna().sum())
        stats['missing_identifier_rows']+=int((chunk.Timestamp.notna() & (chunk.OrgId.isna()|chunk.IncidentId.isna())).sum())
        chunk=chunk[chunk.Timestamp.notna()&chunk.OrgId.notna()&chunk.IncidentId.notna()]
        chunk['IncidentGrade']=chunk['IncidentGrade'].fillna('').str.strip()
        stats['invalid_labels']+=int((~chunk.IncidentGrade.isin(VALID)).sum())
        chunk=chunk[chunk.IncidentGrade.isin(VALID)].copy()
        if len(chunk)==0:
            cx.execute('INSERT OR REPLACE INTO progress VALUES (1,?,?,?)',(signature,chunk_id,json.dumps(stats)));cx.commit();continue
        chunk=chunk.sort_values(['incident_key','Timestamp'],kind='stable')
        counts=chunk.groupby('incident_key').IncidentGrade.nunique()
        stats['within_chunk_label_conflicts']+=int((counts>1).sum())
        agg=chunk.drop_duplicates('incident_key',keep='first').copy()
        agg['conflict']=agg.incident_key.map((counts>1).astype(int))
        agg['ts']=agg.Timestamp.dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        agg['org_key']=agg.OrgId.astype(str)
        for col in features:agg[col]=agg[col].fillna('__MISSING__').astype(str).str.slice(0,100)
        rec=[(str(r['incident_key']),str(r['org_key']),str(r['ts']),str(r['IncidentGrade']),int(r['conflict']),*(str(r[x]) for x in features)) for _,r in agg.iterrows()]
        cx.executemany(sql,rec)
        cx.execute('INSERT OR REPLACE INTO progress VALUES (1,?,?,?)',(signature,chunk_id,json.dumps(stats)))
        cx.commit()
        progress(f'Ingestion checkpoint: chunk {chunk_id}; {stats["total_evidence_rows"]:,} evidence rows; elapsed {(time.monotonic()-start)/60:.1f} min')
    out=pd.read_sql_query('SELECT * FROM incidents ORDER BY ts,incident_key',cx)
    cx.close()
    stats['sampled_incidents_before_exclusion']=len(out)
    stats['inconsistent_grade_incidents']=int((out.conflict>0).sum())
    if config['strict_incident_label_consistency']:
        out=out[out.conflict==0].copy()
    out['y']=out.grade.map(config['label_mapping']).astype(int)
    out['ts']=pd.to_datetime(out.ts,utc=True)
    out['week']=((out.ts.dt.floor('D')-pd.to_timedelta(out.ts.dt.weekday,unit='D')).dt.strftime('%Y-%m-%d'))
    if len(out)<int(config['minimum_incidents']):raise RuntimeError('Insufficient eligible sampled incidents: '+str(len(out)))
    if out.y.nunique()!=2:raise RuntimeError('Both incident classes required')
    stats.update(eligible_sampled_incidents=len(out),n_weeks=out.week.nunique(),positive_incidents=int(out.y.sum()),class_prevalence=float(out.y.mean()),first_timestamp=str(out.ts.min()),last_timestamp=str(out.ts.max()),excluded_conflicted_incidents=int(stats['inconsistent_grade_incidents']) if config['strict_incident_label_consistency'] else 0)
    path=cache.parent/'eligible_incidents.csv.gz';out.to_csv(path,index=False,compression='gzip')
    stats['incident_file_sha256']=sha(path)
    dump(cache.parent/'Data_Integrity_Report.json',stats)
    return path,stats
