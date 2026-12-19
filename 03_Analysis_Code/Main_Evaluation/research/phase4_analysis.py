"""Preregistered Phase 4 analysis; reads only completed, hashed outputs.

Primary inference uses five organization-disjoint streams; day resampling is
reported separately as a conditional sensitivity, never a primary decision.
"""
from __future__ import annotations
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from .common import sha
from .phase4 import LOCK,PHASE3,SELECTION,FIXED,CLASSIFIERS,_write_json

KEY=['stream','classifier','history','seed','t']
DRY_REASON='single stream (dev dry-run)'
DRY_HEADER='DEV DRY-RUN — NOT EVIDENCE'
SELECTABLE=['fixed_000','fixed_010','fixed_020','fixed_040','fixed_100',
            'decay_linear_a50_T06','adaptive_EWMA_tau35_k2p0']


def tinterval(values,dev_dry_run=False):
    """Two-sided 95% Student interval; five streams, df=4 in primary."""
    values=np.asarray(values,float)
    if not np.isfinite(values).all():raise ValueError('STOP: incomplete independent units')
    if dev_dry_run and len(values)==1:
        return dict(estimate=float(values[0]),lower=None,upper=None,SE=None,df=None,n=1,
                    positive_streams=int(values[0]>0),stream_differences=[float(values[0])],
                    reason=DRY_REASON,conclusion=None)
    if len(values)<2:raise ValueError('STOP: incomplete independent units')
    mean=float(np.mean(values));se=float(np.std(values,ddof=1)/np.sqrt(len(values)))
    critical=float(student_t.ppf(.975,len(values)-1))
    return dict(estimate=mean,lower=mean-critical*se,upper=mean+critical*se,
                SE=se,df=len(values)-1,n=len(values),positive_streams=int(np.count_nonzero(values>0)),
                stream_differences=[float(v) for v in values])


def paired(df,a,b,metric='true_recall_normalized',keep=None,streams=None):
    """Stream-level paired contrast, equal-day average then histories/seeds."""
    g=df[(df.config_id.isin((a,b))) & (df.classifier=='SGD_original')].copy()
    if keep is not None:g=g.loc[keep(g)]
    cols=['stream','history','seed','t']
    p=g.pivot(index=cols,columns='config_id',values=metric)
    if a not in p or b not in p or p[[a,b]].isna().any().any():
        raise ValueError('STOP: paired contrast incomplete '+a+' '+b)
    delta=p[a]-p[b]
    return delta.groupby('stream').mean().reindex(streams if streams is not None else [str(i) for i in range(5)]).to_numpy(float)


def decision(df,a,b,margin=0.,keep=None,dev_dry_run=False,streams=None):
    out=tinterval(paired(df,a,b,keep=keep,streams=streams),dev_dry_run=dev_dry_run)
    out.update(a=a,b=b,margin=margin,conclusion=None if dev_dry_run else ('established' if out['lower']> -margin else 'not established'))
    return out


def load_hashed(folder,prereg=None,dev_dry_run=False):
    folder=Path(folder)
    manifest=json.loads((folder/'output_hashes.json').read_text(encoding='utf-8'))['sha256']
    if not manifest or any(sha(folder/k)!=v for k,v in manifest.items()):
        raise ValueError('STOP: Phase 4 output hash verification failed')
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    if integrity['status']!='PASS':
        raise ValueError('STOP: Phase 4 integrity not PASS')
    if dev_dry_run:
        if integrity.get('mode')!='dev':raise ValueError('STOP: dev dry-run refuses evaluation outputs')
    elif integrity.get('mode')!='evaluation':
        raise ValueError('STOP: only complete evaluation outputs may produce primary estimands')
    if prereg is not None and sha(prereg)!=LOCK:raise ValueError('STOP: preregistration hash')
    return pd.read_csv(folder/'policy_daily.csv')


def _finite(v):
    if isinstance(v,(int,float,np.number)):
        return float(v) if np.isfinite(v) else None
    return v


def summary(df,dev_dry_run=False):
    streams=['dev'] if dev_dry_run else [str(i) for i in range(5)]
    if set(df.stream.astype(str))!=set(streams):raise ValueError('STOP: incorrect stream set for analysis mode')
    if len(df)!=14*3*len(streams)*2*10*13:raise ValueError('STOP: incomplete Phase 4 daily grid')
    infer=lambda values:tinterval(values,dev_dry_run=dev_dry_run)
    compare=lambda a,b,m=0.,keep=None,margin=None:decision(df,a,b,m if margin is None else margin,keep=keep,dev_dry_run=dev_dry_run,streams=streams)
    contrast=lambda a,b,metric='true_recall_normalized',keep=None:paired(df,a,b,metric,keep,streams)
    df=df.copy();df['stream']=df.stream.astype(str)
    primary={
     'P1_adaptive_noninferiority_fixed100':compare('adaptive_EWMA_tau35_k2p0','fixed_100',margin=.010),
     'P2_adaptive_superiority_decay':compare('adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06'),
     'secondary_adaptive_superiority_fixed100':compare('adaptive_EWMA_tau35_k2p0','fixed_100')}
    metrics=['true_recall_normalized','yield_immediate','AUROC']
    frontier=[]
    for arm in SELECTABLE:
        d=df[(df.config_id==arm)&(df.classifier=='SGD_original')]
        frontier.append(dict(arm=arm,**{m:float(d[m].mean()) for m in metrics}))
    oracles=[]
    for arm in ('oracle_O1','oracle_O2'):
        d=df[(df.config_id==arm)&(df.classifier=='SGD_original')]
        oracles.append(dict(arm=arm,diagnostic=True,**{m:float(d[m].mean()) for m in metrics}))
    tradeoffs={}
    for other in ('fixed_100','decay_linear_a50_T06'):
        tradeoffs[other]={m:infer(contrast('adaptive_EWMA_tau35_k2p0',other,m)) for m in ('yield_immediate','AUROC','true_recall_normalized')}

    fixed=df[(df.config_id.isin(FIXED))&(df.classifier=='SGD_original')]
    fj=fixed.groupby(['stream','config_id'])['true_recall_normalized'].mean().unstack()
    hindsight={s:dict(config_id=str(fj.loc[s].idxmax()),J=float(fj.loc[s].max())) for s in streams}
    adaptive=df[(df.config_id=='adaptive_EWMA_tau35_k2p0')&(df.classifier=='SGD_original')].groupby('stream')['true_recall_normalized'].mean()
    perstream_fixed=df[(df.config_id=='fixed_100')&(df.classifier=='SGD_original')].groupby('stream')['true_recall_normalized'].mean()
    regret=dict(vs_fixed100={s:float(perstream_fixed.loc[s]-adaptive.loc[s]) for s in streams},
                vs_hindsight={s:float(hindsight[s]['J']-adaptive.loc[s]) for s in streams},
                hindsight_fixed_by_stream=hindsight)

    c5={}
    for classifier in CLASSIFIERS:
        z=df[df.classifier==classifier]
        l=z[z.config_id=='frozen-audit'].set_index(['stream','history','seed','t'])
        r=z[z.config_id=='frozen-priority'].set_index(['stream','history','seed','t'])
        c5[classifier]={m:float((l[m]-r[m]).abs().max()) for m in ('true_recall_normalized','true_recall_raw','AUROC','AP','precision_at_k')}
        if any(v>1e-12 for v in c5[classifier].values()):raise AssertionError('STOP: C5 failure in analysis')
    contrasts={}
    for classifier in CLASSIFIERS:
        contrasts[classifier]={}
        z=df[df.classifier==classifier]
        for h in ('short','expanded'):
            q=z[z.history==h]
            contrasts[classifier][h]={}
            for name,a,b in [('C1','fixed-priority','frozen-priority'),('C4','fixed_100','frozen-random')]:
                p=q[q.config_id.isin((a,b))].pivot(index=['stream','seed','t'],columns='config_id',values='true_recall_normalized')
                contrasts[classifier][h][name]=infer((p[a]-p[b]).groupby('stream').mean().reindex(streams).to_numpy(float))
    audit_history={}
    for h in ('short','expanded'):
        z=df[(df.classifier=='SGD_original')&(df.history==h)]
        p=z[z.config_id.isin(('fixed_020','fixed_000'))].pivot(index=['stream','seed','t'],columns='config_id',values='true_recall_normalized')
        audit_history[h]=dict(by_stream={s:float(x) for s,x in (p['fixed_020']-p['fixed_000']).groupby('stream').mean().items()},
             overall=float((p['fixed_020']-p['fixed_000']).mean()))
    audit_history['expanded_minus_short']=audit_history['expanded']['overall']-audit_history['short']['overall']
    monitoring={}
    for name in ('fixed_010','fixed_020','fixed_040','adaptive_EWMA_tau35_k2p0'):
      z=df[(df.classifier=='SGD_original')&(df.config_id==name)]
      z=z.loc[z['T_last'].notna()]
      monitoring[name]={}
      for method in ('E2','E0'):
        valid=z[[method,'T_last']].replace([np.inf,-np.inf],np.nan).dropna()
        err=valid[method]-valid.T_last
        monitoring[name][method]=dict(bias=float(err.mean()) if len(err) else None,
           MAE=float(err.abs().mean()) if len(err) else None,n=int(len(err)),
           by_stream={str(s):dict(bias=float((v[method]-v.T_last).mean()),
                        MAE=float((v[method]-v.T_last).abs().mean()),n=int(len(v)))
                      for s,v in valid.groupby(z.loc[valid.index,'stream'])})
        if method=='E2':
            valid=z[['E2_analytic_low','E2_analytic_high','T_last']].dropna()
            coverage=float(((valid.T_last>=valid.E2_analytic_low)&(valid.T_last<=valid.E2_analytic_high)).mean()) if len(valid) else None
            monitoring[name][method]['coverage90']=coverage
            monitoring[name][method]['coverage90_by_stream']={str(s):float(((v.T_last>=v.E2_analytic_low)&(v.T_last<=v.E2_analytic_high)).mean())
                for s,v in valid.groupby(z.loc[valid.index,'stream'])}
            monitoring[name][method]['phase1_bias_le_002']=bool(abs(monitoring[name][method]['bias'])<=.02) if monitoring[name][method]['bias'] is not None else None
            monitoring[name][method]['phase1_coverage_ge_080']=bool(coverage>=.8) if coverage is not None else None
      z['H1_gap']=z.reviewed_TPR-z.population_TPR
      monitoring[name]['reviewed_minus_population_TPR']=float(z.H1_gap.mean())
    monitor_H1={arm:float((df[(df.classifier=='SGD_original')&(df.config_id==arm)].reviewed_TPR-
                              df[(df.classifier=='SGD_original')&(df.config_id==arm)].population_TPR).mean())
                for arm in ('fixed_000','fixed_100')}

    z=df[(df.config_id=='frozen-priority')&(df.classifier=='SGD_original')]
    frozen_auc=z.groupby(['stream','history','t']).AUROC.mean().reset_index()
    drift={}
    for (s,h),q in frozen_auc.groupby(['stream','history']):
        diff=float(q.loc[q.t>=9,'AUROC'].mean()-q.loc[q.t<=3,'AUROC'].mean())
        drift[f'{s}|{h}']=dict(AUROC_change=diff,drift_present=diff<=-.03)
    early=lambda frame:frame.t<=5
    late=lambda frame:frame.t>=6
    drift_contrasts={}
    for other in ('decay_linear_a50_T06','fixed_100'):
        drift_contrasts[other]={period:infer(contrast('adaptive_EWMA_tau35_k2p0',other,keep=pred))
             for period,pred in [('early',early),('late',late)]}
        for period,pred in [('early',early),('late',late)]:
            drifts=[tuple(k.split('|')) for k,v in drift.items() if v['drift_present']]
            sub=df[df[['stream','history']].apply(tuple,axis=1).isin(drifts)]
            q=sub[(sub.config_id.isin(('adaptive_EWMA_tau35_k2p0',other)))&(sub.classifier=='SGD_original')]
            q=q.loc[pred(q)]
            if len(q):
                p=q.pivot(index=['stream','history','seed','t'],columns='config_id',values='true_recall_normalized')
                drift_contrasts[other][period+'_drift_present_mean']=float((p['adaptive_EWMA_tau35_k2p0']-p[other]).mean())
            else:drift_contrasts[other][period+'_drift_present_mean']=None
    late_share={arm:float(df[(df.config_id==arm)&(df.classifier=='SGD_original')&(df.t>=6)].share.mean())
                for arm in ('adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06')}
    cumulative={}
    for other in ('fixed_100',):
        cumulative[other]={s:float(v*13) for s,v in zip(streams,contrast(other,'adaptive_EWMA_tau35_k2p0'))}
    cumulative['hindsight']={s:float(13*v) for s,v in regret['vs_hindsight'].items()}
    sensitivity={}

    predicate=lambda z:~((z.stream=='3')&(z.t==9))
    sensitivity['stream3_excludes_June13']={name:compare(a,b,m,keep=predicate)
      for name,a,b,m in [('P1','adaptive_EWMA_tau35_k2p0','fixed_100',.010),('P2','adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06',0.)]}
    sensitivity['stream3_exclusion_applied_rows']=int((~predicate(df)).sum())

    dropped=df.loc[predicate(df)].copy()
    sensitivity['stream3_exclusion_S1']={
      'frontier':[{ 'arm':arm, **{m:float(dropped[(dropped.config_id==arm)&(dropped.classifier=='SGD_original')][m].mean())
             for m in ('true_recall_normalized','AUROC','yield_immediate')}} for arm in SELECTABLE],
      'adaptive_comparisons':{other:{m:infer(contrast('adaptive_EWMA_tau35_k2p0',other,m,keep=predicate))
          for m in ('true_recall_normalized','AUROC','yield_immediate')}
          for other in ('fixed_100','decay_linear_a50_T06')}}
    sensitivity['stream3_exclusion_S2']={}
    for h in ('short','expanded'):
        z=dropped[(dropped.history==h)&(dropped.classifier=='SGD_original')]
        p=z[z.config_id.isin(('fixed_020','fixed_000'))].pivot(index=['stream','seed','t'],columns='config_id',values='true_recall_normalized')
        sensitivity['stream3_exclusion_S2'][h]=float((p['fixed_020']-p['fixed_000']).mean())
    sensitivity['stream3_exclusion_S2']['expanded_minus_short']=sensitivity['stream3_exclusion_S2']['expanded']-sensitivity['stream3_exclusion_S2']['short']
    sensitivity['stream3_exclusion_S3']={}
    for classifier in CLASSIFIERS:
        z=dropped[dropped.classifier==classifier]
        sensitivity['stream3_exclusion_S3'][classifier]={}
        for h in ('short','expanded'):
            q=z[z.history==h]
            sensitivity['stream3_exclusion_S3'][classifier][h]={}
            for name,a,b in [('C1','fixed-priority','frozen-priority'),('C4','fixed_100','frozen-random')]:
                p=q[q.config_id.isin((a,b))].pivot(index=['stream','seed','t'],columns='config_id',values='true_recall_normalized')
                sensitivity['stream3_exclusion_S3'][classifier][h][name]=float((p[a]-p[b]).mean())
    sensitivity['raw_recall_at_10pct_by_stream']={arm:{str(s):float(v) for s,v in
         df[(df.config_id==arm)&(df.classifier=='SGD_original')].groupby('stream').true_recall_raw.mean().items()}
         for arm in SELECTABLE}
    sensitivity['per_history']={}
    for h in ('short','expanded'):
        z=df[df.history==h]
        sensitivity['per_history'][h]={name:decision(z,a,b,m,dev_dry_run=dev_dry_run,streams=streams)
         for name,a,b,m in [('P1','adaptive_EWMA_tau35_k2p0','fixed_100',.010),('P2','adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06',0.)]}
    sensitivity['leave_one_stream_out']={};sensitivity['leave_one_day_out']={}
    for name,a,b in [('P1','adaptive_EWMA_tau35_k2p0','fixed_100'),('P2','adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06')]:
        values=contrast(a,b)
        if dev_dry_run:
            sensitivity['leave_one_stream_out'][name]=dict(estimates=None,min=None,max=None,reason=DRY_REASON)
        else:
            loso=[float(np.mean(np.delete(values,i))) for i in range(5)]
            sensitivity['leave_one_stream_out'][name]=dict(estimates=loso,min=min(loso),max=max(loso))
        lodo=[float(np.mean(contrast(a,b,keep=lambda z,i=i:z.t!=i))) for i in range(13)]
        sensitivity['leave_one_day_out'][name]=dict(estimates=lodo,min=min(lodo),max=max(lodo))

    rng=np.random.default_rng(20261116)
    for name,a,b in [('P1','adaptive_EWMA_tau35_k2p0','fixed_100'),('P2','adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06')]:
        p=df[(df.classifier=='SGD_original')&df.config_id.isin((a,b))].pivot(index=['stream','t','history','seed'],columns='config_id',values='true_recall_normalized')
        days=(p[a]-p[b]).groupby(['stream','t']).mean().unstack().reindex(streams).to_numpy(float)
        if days.shape!=(len(streams),13):raise ValueError('STOP: bootstrap shape')
        reps=[]
        for _ in range(2000):
            samples=[]
            for i in range(len(streams)):
                starts=rng.integers(0,13,size=math.ceil(13/3))
                slots=np.concatenate([(q+np.arange(3))%13 for q in starts])[:13]
                samples.append(float(np.mean(days[i,slots])))
            reps.append(float(np.mean(samples)))
        sensitivity['circular_day_block_bootstrap_'+name]=dict(lower=float(np.quantile(reps,.025)),
            upper=float(np.quantile(reps,.975)),reps=2000,block=3,
            interpretation='conditional within-stream day resampling; not the primary independent-stream interval')

    pair=df[(df.classifier=='SGD_original')&df.config_id.isin(('adaptive_EWMA_tau35_k2p0','decay_linear_a50_T06'))].pivot(
        index=['stream','history','seed','t'],columns='config_id',values='true_recall_normalized')
    delta=(pair['adaptive_EWMA_tau35_k2p0']-pair['decay_linear_a50_T06']).reset_index(name='difference')
    variance={'stream':float(delta.groupby('stream').difference.mean().var(ddof=1)) if not dev_dry_run else None,
              'day_within_stream':float(delta.groupby(['stream','t']).difference.mean().groupby(level=0).var(ddof=1).mean()),
              'seed':float(delta.groupby('seed').difference.mean().var(ddof=1)),
              'history':float(delta.groupby('history').difference.mean().var(ddof=1))}
    return dict(**({'header':DRY_HEADER,'mode':'dev_dry_run','inference_reason':DRY_REASON} if dev_dry_run else {}),primary=primary,S1=dict(frontier=frontier,oracle_diagnostics=oracles,
       differences=tradeoffs,regret=regret),S2=audit_history,
       S3=dict(C1_C4=contrasts,C5_max_abs=c5),S4=dict(monitoring=monitoring,H1_priority_vs_random=monitor_H1),
       drift=dict(threshold=-.03,indicator=drift,contrasts=drift_contrasts,
             late_mean_audit_share=late_share,cumulative_NR_loss=cumulative,
             recovery_time='not estimated; gradual drift with no onset'),
       sensitivity=sensitivity,variance_components=variance,
       decision_rule=DRY_REASON if dev_dry_run else 'primary based only on 5 stream-level two-sided 95% t intervals, df=4')


def analyze(folder,prereg=None,dev_dry_run=False,output=None):
    folder=Path(folder)
    d=load_hashed(folder,prereg,dev_dry_run=dev_dry_run)
    obj=summary(d,dev_dry_run=dev_dry_run)
    destination=Path(output) if output is not None else folder/('analysis_dev_dryrun' if dev_dry_run else 'analysis')
    if destination.resolve()==folder.resolve() or destination.resolve() in (folder/'checkpoints').resolve().parents or (folder/'checkpoints').resolve() in destination.resolve().parents:
        raise ValueError('STOP: analysis cannot overwrite run outputs')
    destination.mkdir(parents=True,exist_ok=True)
    _write_json(destination/'estimands.json',obj)
    if dev_dry_run:
        lines=['# '+DRY_HEADER,'','Mode: development-only analysis pipeline verification.','',
               'No independent-stream inference or scientific decisions are available.','',
               '|Hypothesis|Mean paired difference|95% CI|Decision|','|---|---:|---|---|']
        for name,v in obj['primary'].items():
            lines.append(f'|{name}|{v["estimate"]:.8f}|null ({DRY_REASON})|null|')
        lines+=['','All §§6–8 analysis paths: `estimands.json`.']
    else:
        lines=['# Phase 4 preregistered held-out analysis','',
               'Primary decision unit: five organization-disjoint streams, df=4.','',
               '|Hypothesis|Mean paired difference|95% CI|Decision|','|---|---:|---|---|']
        for name,v in obj['primary'].items():
            lines.append(f'|{name}|{v["estimate"]:.8f}|[{v["lower"]:.8f}, {v["upper"]:.8f}]|{v["conclusion"]}|')
        lines+=['','All secondary estimands, sensitivity results, and diagnostics: `estimands.json`.',
                'A primary result not meeting its declared bound is **not established**.',
                'Oracle outcomes are never selectable; Phase 3 development tuning is not held-out evidence.']
    (destination/'PHASE4_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    _write_json(destination/'analysis_hashes.json',{**({'header':DRY_HEADER} if dev_dry_run else {}),'sha256':{
        name:sha(destination/name) for name in ('estimands.json','PHASE4_REPORT.md')}})
    return obj
