"""Paired day-level analyses. Seeds are replicates, not independent sampling units."""
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .common import dump


def block_sample_mean(arr,length,rng,repeats):
    n=len(arr);length=min(length,n)
    means=[]
    for _ in range(repeats):
        starts=rng.integers(0,n,size=math.ceil(n/length))
        idx=np.concatenate([(s+np.arange(length))%n for s in starts])[:n]
        means.append(np.mean(arr[idx]))
    return np.quantile(means,[.025,.975])


def block_signflip(arr,length,rng,repeats):
    n=len(arr);length=min(length,n)
    blocks=[arr[i:i+length] for i in range(0,n,length)]
    obs=abs(float(np.mean(arr)));count=0
    for _ in range(repeats):
        re=np.concatenate([part*rng.choice([-1,1]) for part in blocks])
        count+=abs(float(np.mean(re)))>=obs
    return (1+count)/(repeats+1)


def analyze(out,config):
    out=Path(out);f=pd.read_csv(out/'policy_period_performance.csv')
    expected=len(config['arms'])*len(config['seeds'])*len(config['delays_in_replay_periods'])
    actual=f[['arm','seed','delay_periods']].drop_duplicates()
    if len(actual)!=expected:raise RuntimeError('Incomplete policy arms; actual='+str(len(actual))+' expected='+str(expected))
    summaries=(f.groupby(['arm','delay_periods'],dropna=False)
               .agg(n_rows=('t','size'),n_periods=('period','nunique'),mean_population_recall_at_budget=('recall_at_evaluation_budget','mean'),mean_population_tpr=('population_tpr_at_half','mean'),mean_reviewed_population_tpr_gap=('reviewed_minus_population_tpr','mean'),mean_population_auc=('population_auc','mean'),total_reviews=('n_reviewed','sum'),total_audit=('audit_count','sum'))
               .reset_index())
    summaries.to_csv(out/'descriptive_policy_summary.csv',index=False)
    rng=np.random.default_rng(91872)
    primary_delay=1 if 1 in config['delays_in_replay_periods'] else config['delays_in_replay_periods'][0]
    contrasts=[]
    for comp in config['retained_exploratory_comparisons']:
        subset=f[f.delay_periods==primary_delay]
        pivot=subset.pivot(index=['period','seed'],columns='arm',values=comp['metric'])
        joined=pivot[[comp['first'],comp['second']]].dropna()
        per_period=joined.assign(effect=joined[comp['first']]-joined[comp['second']]).groupby(level=0).effect.mean().sort_index()
        arr=per_period.to_numpy(float)
        if len(arr)<8:raise RuntimeError('Insufficient paired valid time blocks for '+comp['name']+': '+str(len(arr)))
        row=dict(contrast=comp['name'],metric=comp['metric'],first=comp['first'],second=comp['second'],primary_delay_periods=int(primary_delay),unit='chronological_utc_day_seeds_averaged_within_day',n_calendar_day_blocks=len(arr),mean_difference=float(arr.mean()),n_paired_seed_period_rows=len(joined),role='EXPLORATORY_RETAINED_CONTRAST_AFTER_TEMPORAL_AMENDMENT')
        for length in config['time_block_bootstrap_lengths']:
            lo,hi=block_sample_mean(arr,length,rng,config['bootstrap_repetitions'])
            row[f'block{length}_ci_low']=float(lo);row[f'block{length}_ci_high']=float(hi)
            row[f'block{length}_signflip_p_exploratory']=float(block_signflip(arr,length,rng,config['bootstrap_repetitions']))
        contrasts.append(row)
    contrasts=pd.DataFrame(contrasts)

    primary_length=4 if 4 in config['time_block_bootstrap_lengths'] else config['time_block_bootstrap_lengths'][0]
    pc=f'block{primary_length}_signflip_p_exploratory'
    order=np.argsort(contrasts[pc].values);p=contrasts[pc].values
    adj=np.empty(len(p),dtype=float);max_adj=0
    for rank,index in enumerate(order):
        max_adj=max(max_adj,min(1.,p[index]*(len(p)-rank)))
        adj[index]=max_adj
    contrasts['holm_adjusted_p_exploratory']=adj
    contrasts['statistical_caution']='block_signflip_assumes_approximate_symmetry_and_daily_exchangeability; only exploratory; no causal population generalization'
    contrasts.to_csv(out/'exploratory_policy_contrasts.csv',index=False)

    f[f.arm.str.startswith('frozen')].to_csv(out/'frozen_model_negative_control.csv',index=False)
    inter=(f.groupby(['arm','delay_periods','period'],dropna=False)
           .agg(mean_recall=('recall_at_evaluation_budget','mean'),mean_review_gap=('reviewed_minus_population_tpr','mean'))
           .reset_index())
    inter.to_csv(out/'delay_selection_interactions.csv',index=False)

    sel=pd.read_csv(out/'feedback_selection_log.csv.gz')
    props=sel.groupby(['arm','seed','delay_periods']).agg(n_reviews=('selection_probability','size'),min_propensity=('selection_probability','min'),mean_propensity=('selection_probability','mean'),random_audit_reviews=('randomized_audit','sum')).reset_index()
    props.to_csv(out/'propensity_diagnostics.csv',index=False)
    if not sel.selection_probability.between(0,1,inclusive='both').all() or (sel.selection_probability<=0).any():raise RuntimeError('Invalid selection probabilities')
    dump(out/'Statistical_Readiness_Report.json',dict(status='EXPLORATORY_POST_INGESTION_TEMPORAL_AMENDMENT',n_time_blocks=int(f.period.nunique()),primary_delay_periods=primary_delay,retained_exploratory_contrasts=contrasts[['contrast','mean_difference','n_calendar_day_blocks','holm_adjusted_p_exploratory']].to_dict(orient='records'),limitations=['UTC calendar days may remain dependent','Post-ingestion amendment based on timestamp density; not a prospective confirmatory replication','Only 13 contiguous days of observation; dependent organizational events possible','No observed historical analyst-review probabilities or label-availability times','Released GUIDE labels do not represent every unlabeled operational alert','Two-sided p values from block sign-flip are exploratory under assumptions']))
    return len(contrasts)
