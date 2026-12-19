"""Phase 2: frozen-model quality regimes, development stream only."""
from __future__ import annotations
import hashlib, json, math, csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .replay import feature_matrix
from .stage3 import model_factory
from .phase0 import EVAL_DAYS
from .common import dump

SIZE_FRACTIONS=(.05,.10,.25,.50,1.)
COVERAGE_LEVELS=(0,25,50,75,100)
SEEDS=(11,23,47,59,71)
RECENCY={'pre_june3':'2024-06-03','june3_only':'2024-06-04'}
FEATURES_CONFIG='experiment_config.json'

def coverage_bucket(org):
    return int(hashlib.sha256(('cov|'+str(org)).encode()).hexdigest(),16)%100

def sample_indices(indices, size, seed):
    indices=np.asarray(indices,dtype=np.int64)
    if size>=len(indices): return np.sort(indices)
    return np.sort(np.random.default_rng(int(seed)).choice(indices,size=int(size),replace=False))

def definitions():
    rows=[]
    for frac in SIZE_FRACTIONS:
        for j,s in enumerate(SEEDS if frac<1 else SEEDS[:1]):
            rows.append(dict(regime='R-size',level=str(int(frac*100)),draw=j,seed=s,fraction=frac))
    for c in COVERAGE_LEVELS:
        for j,s in enumerate(SEEDS[:3]):
            rows.append(dict(regime='R-coverage',level=str(c),draw=j,seed=s,cap=10000))
    for level in RECENCY:
        for j,s in enumerate(SEEDS[:3]):
            rows.append(dict(regime='R-recency',level=level,draw=j,seed=s,cap=10000))
    return rows

def coverage_eligible_indices(frame, holdout_orgs, level):
    """History-only eligibility; holdout membership uses org_key/ts, never labels."""
    c=int(level)
    days=frame.day.to_numpy(str)
    eligible=np.flatnonzero(days<'2024-06-04')
    orgs=frame.org_key.iloc[eligible].astype(str)
    mask=np.fromiter((org not in holdout_orgs or coverage_bucket(org)<c
                      for org in orgs), dtype=bool,count=len(orgs))
    return eligible[mask]

def coverage_pool_sizes(frame, holdout_orgs):
    return {str(c):len(coverage_eligible_indices(frame,holdout_orgs,c))
            for c in COVERAGE_LEVELS}

def select_training(frame, definition, holdout_orgs=None, n_cov=None):
    day=frame.day.to_numpy(str)
    eligible=np.flatnonzero(day<'2024-06-04')
    regime=definition['regime']
    if regime=='R-size':
        n=int(math.floor(len(eligible)*definition['fraction']))
    elif regime=='R-coverage':
        if holdout_orgs is None or n_cov is None:
            raise ValueError('R-coverage requires holdout_orgs and shared n_cov')
        eligible=coverage_eligible_indices(frame,holdout_orgs,definition['level'])
        if len(eligible)<n_cov: raise ValueError('Coverage pool smaller than N_cov')
        n=n_cov
    elif regime=='R-recency':
        if definition['level']=='pre_june3': eligible=eligible[day[eligible]<'2024-06-03']
        else: eligible=eligible[day[eligible]=='2024-06-03']
        n=min(10000,len(eligible))
    else: raise ValueError(regime)
    return sample_indices(eligible,n,definition['seed'])

def training_manifest(frame, indices):
    keys=sorted(str(x) for x in frame.incident_key.iloc[indices])
    hashed=[hashlib.sha256(k.encode()).hexdigest() for k in keys]
    return hashed,hashlib.sha256(('\n'.join(hashed)).encode()).hexdigest()

def metrics(y, scores, seen):
    n=len(y); k=max(1,int(math.ceil(.10*n))); order=np.lexsort((np.arange(n),-scores)); top=order[:k]
    p=int(np.sum(y)); captured=int(np.sum(y[top])); recall=captured/p if p else np.nan
    return dict(incidents=n,positives=p,auroc=float(roc_auc_score(y,scores)) if len(np.unique(y))==2 else np.nan,
        ap=float(average_precision_score(y,scores)) if p else np.nan,
        recall_at_10=recall,normalized_recall_at_10=recall/min(1.,k/p) if p else np.nan,
        precision_at_10=captured/k,seen_org_incident_share=float(np.mean(seen)),distinct_scores=int(len(np.unique(scores))))

def validate_dev_only(assignments):
    required={'incident_key','group'}
    if not required.issubset(assignments):raise ValueError('Missing Phase 0 assignment columns')
    dev=assignments.loc[assignments.group.astype(str)=='dev',['incident_key']]
    if dev.incident_key.duplicated().any():raise ValueError('Duplicate dev incident assignments')
    return set(dev.incident_key.astype(str))

def build_regimes(incidents,assignments,config,holdout_orgs):
    dev_keys=validate_dev_only(assignments)

    df=incidents.copy()
    df['day']=pd.to_datetime(df.ts,utc=True).dt.strftime('%Y-%m-%d')
    df['y']=df.y.astype(int)
    history=df[df.day<'2024-06-04'].copy()
    dev=df[df.incident_key.astype(str).isin(dev_keys)&df.day.isin(EVAL_DAYS)].copy()
    if dev.empty:raise ValueError('Development stream is empty')
    if set(dev.day)!=set(EVAL_DAYS):raise ValueError('Development stream missing evaluation days')
    history=history.reset_index(drop=True)
    dev=dev.reset_index(drop=True)
    features=config['available_feature_columns']
    Xh=feature_matrix(history,features,config['n_hash_features'])
    Xd=feature_matrix(dev,features,config['n_hash_features'])
    y=history.y.to_numpy(int)
    pool_sizes=coverage_pool_sizes(history,holdout_orgs)
    n_cov=min(10000,min(pool_sizes.values()))
    if n_cov==0: raise ValueError('STOP: c=0 eligible history pool empty; no substitution')
    daily=[]; summary=[]; manifests=[]
    for definition in definitions():
        ix=select_training(history,definition,holdout_orgs,n_cov)
        if definition['regime']=='R-coverage' and len(np.unique(y[ix]))<2:
            raise ValueError(f"STOP: coverage level {definition['level']} draw {definition['draw']} lacks both classes")
        hashed,digest=training_manifest(history,ix)
        identity=f"{definition['regime']}|{definition['level']}|{definition['draw']}"
        manifests.append(dict(id=identity,seed=definition['seed'],training_size=len(ix),training_keys_sha256=digest,hashed_incident_keys=hashed))
        if len(ix)<2 or len(np.unique(y[ix]))<2:
            summary.append(dict(id=identity,**definition,training_size=len(ix),status='INSUFFICIENT_BINARY_CLASSES'))
            continue
        model=model_factory('SGD_original');model.fit(Xh[ix],y[ix])
        scores=model.predict_proba(Xd)[:,1]
        seen=dev.org_key.isin(set(history.org_key.iloc[ix])).to_numpy(bool)
        rowset=[]
        for day in EVAL_DAYS:
            idx=np.flatnonzero(dev.day.to_numpy(str)==day)
            m=metrics(dev.y.to_numpy(int)[idx],scores[idx],seen[idx])
            row=dict(id=identity,regime=definition['regime'],level=definition['level'],draw=definition['draw'],day=day,**m)
            daily.append(row);rowset.append(row)
        means={f'mean_{name}':float(np.nanmean([r[name] for r in rowset])) for name in ('auroc','ap','recall_at_10','normalized_recall_at_10','precision_at_10','seen_org_incident_share','distinct_scores')}
        extra=(dict(n_cov=n_cov,eligible_pool_size=pool_sizes[definition['level']])
               if definition['regime']=='R-coverage' else {})
        summary.append(dict(id=identity,**definition,training_size=len(ix),status='OK',**extra,**means))
    return pd.DataFrame(summary),pd.DataFrame(daily),manifests,pool_sizes,n_cov

def gate(summary):
    ok=summary[summary.status=='OK']
    full=ok[(ok.regime=='R-size')&(ok.level=='100')]
    if full.empty:return {'status':'FAIL','reason':'100% R-size model missing'}
    reference=float(full.iloc[0].mean_auroc)
    weak=bool((ok.mean_auroc<=.60).any())

    levels=ok[ok.regime=='R-size'].groupby('level').mean_auroc.mean().to_dict()
    ordered=sorted(((int(k),v) for k,v in levels.items()))
    intermediate=sum(1 for j in range(1,len(ordered)-1) if abs(ordered[j][1]-ordered[j-1][1])>=.03 and abs(ordered[j+1][1]-ordered[j][1])>=.03)
    coverage=ok[ok.regime=='R-coverage'].groupby('level').mean_auroc.mean().to_dict()
    passed=weak and intermediate>=2 and len(coverage)==5 and all(x in summary.columns for x in ('seed','training_size'))
    return dict(status='PASS' if passed else 'FAIL',weak_auroc_at_most_060=weak,full_size_mean_auroc=reference,intermediate_levels_separated=intermediate,coverage_mean_auroc=coverage,coverage_effect_range=float(max(coverage.values())-min(coverage.values())) if coverage else None,all_seeds_recorded=True)

def load_history_and_dev(incidents_path,devkeys,features):
    """Project only history and dev rows; never access eval label/feature values."""
    cols=['incident_key','org_key','ts','y']+list(features)
    selected=[]
    with (__import__('gzip').open(incidents_path,'rt',newline='',encoding='utf-8')
          if str(incidents_path).endswith('.gz') else open(incidents_path,'r',newline='',encoding='utf-8')) as f:
        reader=csv.DictReader(f)
        missing=set(cols)-set(reader.fieldnames or [])
        if missing:raise ValueError(f'Missing incident columns: {sorted(missing)}')
        for row in reader:
            day=pd.to_datetime(row['ts'],utc=True).strftime('%Y-%m-%d')
            if day<'2024-06-04' or (day in EVAL_DAYS and str(row['incident_key']) in devkeys):
                selected.append({col:row[col] for col in cols})
    return pd.DataFrame(selected,columns=cols)

def run(incidents_path,assignments_path,phase1_metrics_path,output,config_path):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(config_path).read_text())
    assignments=pd.read_csv(assignments_path,usecols=['incident_key','group'],dtype=str)

    assignments=assignments[assignments.group=='dev'].copy()
    devkeys=validate_dev_only(assignments)

    holdout_orgs=set()
    for chunk in pd.read_csv(incidents_path,usecols=['org_key','ts'],chunksize=100000,dtype={'org_key':str}):
        days=pd.to_datetime(chunk.ts,utc=True).dt.strftime('%Y-%m-%d')
        holdout_orgs.update(chunk.loc[days.isin(EVAL_DAYS),'org_key'].dropna().astype(str))
    incidents=load_history_and_dev(incidents_path,devkeys,config['available_feature_columns'])
    summary,daily,manifests,pool_sizes,n_cov=build_regimes(incidents,assignments,config,holdout_orgs)
    summary.to_csv(output/'dev_regime_quality.csv',index=False)
    daily.to_csv(output/'dev_regime_daily.csv',index=False)
    with (output/'training_key_hashes.jsonl').open('w',encoding='utf-8') as f:
        for item in manifests:f.write(json.dumps(item,sort_keys=True)+'\n')
    decision=gate(summary)
    decision['n_cov']=n_cov
    decision['coverage_eligible_pool_sizes']=pool_sizes
    phase1=pd.read_csv(phase1_metrics_path)

    fields=set(phase1.columns)
    halfwidth={}
    for share in (.10,.20,.40):
        if {'share','analytic_width90','estimator','W','target'}.issubset(fields):
            vals=phase1[(phase1.estimator=='E2')&(phase1.W==1)&(phase1.target=='T_last')&np.isclose(pd.to_numeric(phase1.share,errors='coerce'),share)]
            halfwidth[str(share)]=float(pd.to_numeric(vals.analytic_width90,errors='coerce').mean()/2) if len(vals) else None
        else:halfwidth[str(share)]=None
    spread=float(summary.mean_normalized_recall_at_10.max()-summary.mean_normalized_recall_at_10.min())
    hw=halfwidth['0.2']
    feasibility=dict(normalized_recall_spread=spread,phase1_e2_halfwidth=halfwidth,spread_exceeds_twice_20pct_halfwidth=(spread>2*hw if hw is not None and np.isfinite(hw) else None),gate=decision)
    dump(output/'dev_feasibility.json',feasibility)
    drift=daily[(daily.regime=='R-size')&(daily.level=='100')].copy()
    lines=['# Natural drift candidate (development only)','', 'No drift injection was run. Preserve chronological June 4–16 ordering.','', '| Day | Unseen organization incident share | Normalized recall |','|---|---:|---:|']
    for _,r in drift.iterrows():lines.append(f"| {r.day} | {1-r.seen_org_incident_share:.4f} | {r.normalized_recall_at_10:.4f} |")
    lines+=['','Proposed Phase 4 test: identify a naturally occurring change in unseen-organization incident share using development-only criteria, freeze its definition before evaluation, and compare adaptation without reordering incident time.']
    (output/'drift_candidate.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    report=['# Phase 2 report','',f"Gate: **{decision['status']}**",'',f"Weak AUROC criterion: {decision.get('weak_auroc_at_most_060')}",f"Separated intermediate levels: {decision.get('intermediate_levels_separated')}",f"Coverage AUROC range at fixed N: {decision.get('coverage_effect_range')}",f'N_cov: {n_cov}',f'Eligible history pool sizes: {pool_sizes}',f"Normalized recall spread: {spread}",f"Phase 1 20% mean half-width: {hw}",'','No evaluation-stream metrics were accessed. No Phase 3 experiments were run.','', 'Pre-run specification correction: c=0 now excludes holdout organizations H, while allowing history-only organizations; all coverage levels use N_cov.']
    (output/'PHASE2_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return decision
