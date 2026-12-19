"""Preregistered Phase 2b small-N experiment: development stream only.

This module is additive; accepted Phase 0/1 and failed Phase 2 logic are untouched.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from . import phase2 as p2
from .phase0 import EVAL_DAYS
from .replay import feature_matrix
from .stage3 import model_factory

SEEDS = (11, 23, 47, 59, 71)
SIZES = (100, 250, 500, 1000, 2000)
LADDER = (100, 250, 500, 1000, 2000, 3747, 74958)


def verify_frozen(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    claimed = data.get('configuration_sha256')
    unsealed = {k:v for k,v in data.items() if k!='configuration_sha256'}
    actual = hashlib.sha256(json.dumps(unsealed,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if not claimed or claimed != actual:
        raise ValueError('Phase 2b frozen configuration hash mismatch; STOP')
    expected = ([dict(regime='R-small', level=str(n),draw=j,seed=seed,size=n)
                 for n in SIZES for j,seed in enumerate(SEEDS)])
    for lev,frac,ss in (('5',.05,SEEDS),('100',1.0,SEEDS[:1])):
        for j,seed in enumerate(ss):
            expected.append(dict(regime='R-size',level=lev,draw=j,seed=seed,
                fraction=frac,phase2_anchor_id=f'R-size|{lev}|{j}',
                expected_training_size=3747 if lev=='5' else 74958))
    if data.get('definitions') != expected:
        raise ValueError('Phase 2b definitions differ from preregistered sizes/seeds/anchors; STOP')
    gate=data.get('gate',{})
    if (gate.get('ladder')!=list(LADDER) or gate.get('weak_auroc_max')!=.60 or
        gate.get('minimum_intermediate_levels')!=2 or gate.get('minimum_neighbor_auroc_gap')!=.03 or
        gate.get('require_all_binary_classes') is not True):
        raise ValueError('Phase 2b gate differs from preregistration; STOP')
    if (data.get('model')!='SGD_original' or data.get('alpha')!=1e-4 or
        data.get('random_state')!=99 or data.get('training_cutoff_exclusive')!='2024-06-04' or
        data.get('expected_full_history_size')!=74958 or data.get('development_group')!='dev'):
        raise ValueError('Phase 2b experiment metadata mismatch; STOP')
    return data


def sampled_indices(history,definition):
    if definition['regime']=='R-small':
        eligible=np.flatnonzero(history.day.to_numpy(str)<'2024-06-04')
        n=int(definition['size'])
        if len(eligible)<n:raise ValueError(f'STOP: insufficient history for N={n}')
        return p2.sample_indices(eligible,n,definition['seed'])
    if definition['regime']=='R-size':
        return p2.select_training(history,definition)
    raise ValueError('Unexpected Phase 2b regime')


def _level_key(d):
    return int(d['size']) if d['regime']=='R-small' else int(d['expected_training_size'])


def execute(incidents,assignments,feature_config,frozen,synthetic=False):
    devkeys=p2.validate_dev_only(assignments)
    df=incidents.copy()
    df['day']=pd.to_datetime(df.ts,utc=True).dt.strftime('%Y-%m-%d')
    df['y']=df.y.astype(int)
    history=df[df.day<'2024-06-04'].copy().reset_index(drop=True)
    dev=df[df.incident_key.astype(str).isin(devkeys)&df.day.isin(EVAL_DAYS)].copy().reset_index(drop=True)
    if not synthetic and len(history)!=frozen['expected_full_history_size']:
        raise ValueError('STOP: full history size differs from preregistered 74958; no substituted anchor')
    if len(history)<max(SIZES):raise ValueError('STOP: insufficient historical incidents for R-small N=2000')
    if dev.empty or set(dev.day)!=set(EVAL_DAYS):raise ValueError('STOP: development stream missing required days')
    features=feature_config['available_feature_columns']
    if (features!=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole'] or
        feature_config['n_hash_features']!=frozen['n_hash_features']):
        raise ValueError('STOP: feature configuration differs from frozen Phase 2 features/hashing')
    Xh=feature_matrix(history,features,feature_config['n_hash_features'])
    Xd=feature_matrix(dev,features,feature_config['n_hash_features'])
    y=history.y.to_numpy(int)
    devy=dev.y.to_numpy(int)
    devdays=dev.day.to_numpy(str)
    daily=[]; quality=[]; manifests=[]
    for definition in frozen['definitions']:
        ix=sampled_indices(history,definition)
        if not synthetic and definition['regime']=='R-size' and len(ix)!=definition['expected_training_size']:
            raise ValueError('STOP: Phase 2 anchor sample size mismatch')
        identity=f"{definition['regime']}|{definition['level']}|{definition['draw']}"
        if len(np.unique(y[ix]))!=2:
            raise ValueError(f'STOP: {identity} training draw lacks both classes; no redraw or substitution')
        keys,digest=p2.training_manifest(history,ix)
        manifests.append(dict(id=identity,seed=definition['seed'],training_size=len(ix),
                              training_keys_sha256=digest,hashed_incident_keys=keys))
        model=model_factory('SGD_original')
        model.fit(Xh[ix],y[ix])
        scores=model.predict_proba(Xd)[:,1]
        seen=dev.org_key.isin(set(history.org_key.iloc[ix])).to_numpy(bool)
        rows=[]
        for day in EVAL_DAYS:
            pos=np.flatnonzero(devdays==day)
            m=p2.metrics(devy[pos],scores[pos],seen[pos])
            prevalence=float(m['positives']/m['incidents'])
            row=dict(id=identity,regime=definition['regime'],level=definition['level'],
                     ladder_n=_level_key(definition),draw=definition['draw'],day=day,
                     prevalence=prevalence,**m)
            daily.append(row);rows.append(row)
        means={f'mean_{name}':float(np.nanmean([r[name] for r in rows])) for name in
            ('auroc','ap','recall_at_10','normalized_recall_at_10','precision_at_10',
             'seen_org_incident_share','distinct_scores')}
        quality.append(dict(id=identity,regime=definition['regime'],level=definition['level'],
            ladder_n=_level_key(definition),draw=definition['draw'],seed=definition['seed'],
            training_size=len(ix),status='OK',**means))
    return pd.DataFrame(quality),pd.DataFrame(daily),manifests


def gate(quality,ladder=LADDER):
    """Test level-means (never draw minima), ordered ladder, and draw completeness."""
    expected={('R-small',str(n),j) for n in SIZES for j in range(5)}
    expected|={('R-size','5',j) for j in range(5)}|{('R-size','100',0)}
    observed={(str(r.regime),str(r.level),int(r.draw)) for r in quality.itertuples()}
    complete=(len(quality)==31 and observed==expected and
              'status' in quality and quality.status.eq('OK').all() and
              'mean_auroc' in quality and np.isfinite(pd.to_numeric(quality.mean_auroc,errors='coerce')).all())
    levels={}
    if 'ladder_n' in quality and 'mean_auroc' in quality:
        levels={int(k):float(v) for k,v in quality.groupby('ladder_n').mean_auroc.mean().items()}
    ordered=[levels.get(n,float('nan')) for n in ladder]
    small={str(n):levels.get(n,None) for n in SIZES}
    weak=bool(all(np.isfinite(v) for v in small.values()) and any(v<=.60 for v in small.values()))

    monotone=bool(all(np.isfinite(v) for v in ordered) and
                  all(ordered[j]<=ordered[j+1] for j in range(len(ordered)-1)))
    gaps=[]; separated=[]
    for j in range(1,len(ladder)-1):
        left=abs(ordered[j]-ordered[j-1]);right=abs(ordered[j+1]-ordered[j])
        good=bool(np.isfinite(left) and np.isfinite(right) and left>=.03 and right>=.03)
        gaps.append(dict(level=ladder[j],left_gap=float(left),right_gap=float(right),separated=good))
        if good:separated.append(ladder[j])
    checks=dict(weak_rsmall_level_mean_at_most_060=weak,
                two_interior_levels_separated=len(separated)>=2,
                all_draws_have_both_classes=bool(complete))
    return dict(status='PASS' if all(checks.values()) else 'FAIL',criteria=checks,
        rsmall_level_means=small,ladder_level_means={str(n):v for n,v in zip(ladder,ordered)},
        interior_gaps=gaps,separated_interior_levels=separated,
        ladder_monotone_nondecreasing=monotone,
        required_interior_count=2,minimum_gap=.03,required_draws=31,observed_draws=len(quality))


def _variance_components(daily,metric):
    """Balanced 7x13 level/day cells (draws averaged within each cell).

    Population variance of level-day cell means decomposes orthogonally into
    between-level + between-day + interaction, using equal cell weights.
    Within-draw variability is reported separately (not pooled into these terms).
    """
    cells=daily.groupby(['ladder_n','day'])[metric].mean().unstack('day')
    cells=cells.reindex(index=list(LADDER),columns=list(EVAL_DAYS))
    x=cells.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        return dict(status='UNDEFINED',reason='Non-finite daily level-mean metric',between_level=None,
                    between_day=None,interaction=None,total=None)
    grand=float(x.mean())
    levelmean=x.mean(axis=1)
    daymean=x.mean(axis=0)
    between_level=float(np.mean((levelmean-grand)**2))
    between_day=float(np.mean((daymean-grand)**2))
    interaction=float(np.mean((x-levelmean[:,None]-daymean[None,:]+grand)**2))
    total=float(np.mean((x-grand)**2))
    draw_var=float(daily.groupby(['ladder_n','day'])[metric].var(ddof=0).mean())
    return dict(status='OK',between_level=between_level,between_day=between_day,
                interaction=interaction,total=total,within_cell_draw_variance=draw_var,
                convention='population variance, equal weights across 7 levels and 13 days; draw averages per cell')


def feasibility(quality,daily):
    means=quality.groupby('ladder_n')[['mean_auroc','mean_normalized_recall_at_10']].mean().reindex(LADDER)
    norm=means.mean_normalized_recall_at_10
    auc=means.mean_auroc
    ns=float(norm.max()-norm.min());aus=float(auc.max()-auc.min())
    return dict(normalized_recall_level_mean_spread=ns,comparison_twice_phase1_halfwidth=0.209,
                spread_exceeds_0209=bool(ns>0.209),auroc_level_mean_spread=aus,
                level_means={str(int(n)):dict(auroc=float(row.mean_auroc),normalized_recall_at_10=float(row.mean_normalized_recall_at_10))
                             for n,row in means.iterrows()},
                variance_decomposition=dict(auroc=_variance_components(daily,'auroc'),
                    normalized_recall_at_10=_variance_components(daily,'normalized_recall_at_10')),
                note='Descriptive feasibility only; not part of Phase 2b gate')


def _dump(path,obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def output_hashes(output):
    output=Path(output)
    files=['dev_regime_quality.csv','dev_regime_daily.csv','training_key_hashes.jsonl',
           'dev_feasibility.json','gate.json','PHASE2b_REPORT.md']
    if (output/'phase2_no_coverage_identity.json').exists():files.append('phase2_no_coverage_identity.json')
    result={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in files}
    _dump(output/'output_hashes.json',dict(sha256=result,exclusion='output_hashes.json cannot hash itself'))
    return result


def write_outputs(output,quality,daily,manifests,decision,feas,config_hash):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    quality.to_csv(output/'dev_regime_quality.csv',index=False,encoding='utf-8')
    daily.to_csv(output/'dev_regime_daily.csv',index=False,encoding='utf-8')
    with (output/'training_key_hashes.jsonl').open('w',encoding='utf-8') as f:
        for item in manifests:f.write(json.dumps(item,sort_keys=True)+'\n')
    _dump(output/'gate.json',decision)
    _dump(output/'dev_feasibility.json',feas)
    report=['# Phase 2b development-only report','',
        'Phase 2 gate verdict: FAIL (final, unchanged). Phase 2b is a separately declared experiment.',
        f'Phase 2b configuration SHA-256: `{config_hash}`',
        f"Phase 2b gate: **{decision['status']}**",'',
        f"Weak R-small level mean ≤ 0.60: {decision['criteria']['weak_rsmall_level_mean_at_most_060']}",
        f"Separated interior levels: {decision['separated_interior_levels']}",
        f"Ladder monotone nondecreasing (descriptive, not gate): {decision['ladder_monotone_nondecreasing']}",
        f"All 31 draws complete and binary: {decision['criteria']['all_draws_have_both_classes']}",
        f"Normalized-recall level-mean spread: {feas['normalized_recall_level_mean_spread']:.6f} versus 0.209 (descriptive)",
        f"AUROC level-mean spread: {feas['auroc_level_mean_spread']:.6f}",'',
        'Daily AUROC and normalized-recall variance decomposition is in dev_feasibility.json.',
        'All model evaluations use the development stream. Evaluation-stream labels/features are not selected.',
        'No Phase 3 work or GUIDE experiment was performed during this implementation stage.']
    (output/'PHASE2b_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return output_hashes(output)


def run(incidents_path,assignments_path,output,feature_config_path,frozen,synthetic=False):

    features=json.loads(Path(feature_config_path).read_text(encoding='utf-8'))
    assignments=pd.read_csv(assignments_path,usecols=['incident_key','group'],dtype=str)
    assignments=assignments.loc[assignments.group=='dev'].copy()
    devkeys=p2.validate_dev_only(assignments)
    incidents=p2.load_history_and_dev(incidents_path,devkeys,features['available_feature_columns'])
    quality,daily,manifests=execute(incidents,assignments,features,frozen,synthetic=synthetic)
    decision=gate(quality)
    feas=feasibility(quality,daily)
    hashes=write_outputs(output,quality,daily,manifests,decision,feas,frozen['configuration_sha256'])
    return decision,hashes
