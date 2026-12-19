"""Phase 1 development-only monitoring evaluation. No evaluation-stream metrics.

Audit-only E1 is a *biased proxy* for population recall when priority slots
have zero audit inclusion probability. E2 uses the full two-stratum design.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .phase0 import EVAL_DAYS, organization_bucket
from .replay import feature_matrix, select_review
from .stage3 import model_factory
from .common import dump, sha

SHARES=(.05,.10,.20,.40)
WINDOWS=(1,3,5)
SEEDS=(11,23,47,59,71,83,97,109,127,149)
DELAY=2
BOOTSTRAPS=2000

def select_day(scores, labels, share, rng, budget=.08, top=.10):
    n=len(scores)
    selected, pi, flags, b=select_review('priority_audit',np.asarray(scores),budget,share,rng)
    ranks=np.empty(n,dtype=int)
    ranks[np.lexsort((np.arange(n),-np.asarray(scores)))]=np.arange(1,n+1)
    k=max(1,math.ceil(top*n))
    a=int(flags.sum()); p=b-a
    assert p+a==len(selected) and np.all(pi[flags==0]==1)
    if a: assert np.allclose(pi[flags==1],a/(n-b+a))
    records=[]
    for j, prob, audit in zip(selected,pi,flags):
        records.append(dict(index=int(j),score=float(scores[j]),rank=int(ranks[j]),stratum='audit' if audit else 'priority',pi=float(prob),label=int(labels[j]),in_top=int(ranks[j]<=k)))
    truth=dict(recall=float(np.sum(np.asarray(labels)[ranks<=k])/sum(labels)) if sum(labels)>0 else np.nan,
               precision=float(np.mean(np.asarray(labels)[ranks<=k])),
               normalized=float(np.sum(np.asarray(labels)[ranks<=k])/sum(labels)/min(1,k/sum(labels))) if sum(labels)>0 else np.nan,
               positives=int(sum(labels)),k=k,n=n)
    return records,truth

def estimate(days, method='E2', bootstrap=False, rng=None, smoothing=.5):
    """Sum daily HT totals before taking a ratio. Days are released review-day cohorts."""
    numerator=denominator=0.
    pp=pn=ap=an=0.
    for frame in days:
        priority=frame[frame.stratum=='priority']
        audit=frame[frame.stratum=='audit']
        if bootstrap and len(audit):
            audit=audit.iloc[rng.integers(0,len(audit),len(audit))]
        if method=='E0':
            observed=pd.concat([priority,audit],ignore_index=True)
        elif method=='E1':
            observed=audit
        elif method in ('E2','E3'):
            observed=pd.concat([priority,audit],ignore_index=True)
        else: raise ValueError(method)
        if method=='E3':
            pp+=float(priority.label.sum());pn+=len(priority)
            ap+=float(audit.label.sum());an+=len(audit)
        else:
            w=np.ones(len(observed)) if method=='E0' else 1/observed.pi.to_numpy(float)
            y=observed.label.to_numpy(float)
            numerator+=float(np.dot(w*y,observed.in_top.to_numpy(float)))
            denominator+=float(np.dot(w,y))
    if method=='E3':
        return ((pp+smoothing)/(pn+2*smoothing))/((ap+smoothing)/(an+2*smoothing)) if pn and an else np.nan
    return numerator/denominator if denominator>0 else np.nan

def analytic_interval(days, method='E2', alpha_z=1.6448536269514722):
    """Delta-method HT ratio variance, SRSWOR finite-population correction.
    Only audit stratum is random; priority is a census. Includes covariance
    between estimated numerator and denominator through residual linearization.
    """
    est=estimate(days,method)
    if not np.isfinite(est):return np.nan,np.nan
    denominator=0.; variance=0.
    for frame in days:
        obs=frame if method in ('E0','E2') else frame[frame.stratum=='audit']
        denominator+=float(np.sum(obs.label/obs.pi))
        a=frame[frame.stratum=='audit']; m=len(a)
        if m<2:continue
        pi=float(a.pi.iloc[0]); N=round(m/pi)
        residual=a.label.to_numpy(float)*(a.in_top.to_numpy(float)-est)
        variance+=N*N*(1-m/N)*float(np.var(residual,ddof=1))/m
    if denominator<=0:return np.nan,np.nan
    se=np.sqrt(max(variance,0))/denominator
    return max(0.,est-alpha_z*se),min(1.,est+alpha_z*se)

def bootstrap_interval(days, method='E2', B=BOOTSTRAPS, rng=None):
    """Vectorized SRSWOR audit resampling; priority census remains fixed.

    Each released day is converted to arrays once, and each day gets one
    (B,m) integer draw. HT totals are pooled before computing the ratio.
    """
    if rng is None: rng=np.random.default_rng(0)
    num=np.zeros(B); den=np.zeros(B)
    for frame in days:
        a=frame[frame.stratum=='audit']
        p=frame[frame.stratum=='priority']
        if method=='E0':
            pw=np.ones(len(p)); aw=np.ones(len(a))
        elif method=='E1':
            pw=np.zeros(len(p)); aw=1/a.pi.to_numpy(float)
        elif method=='E2':
            pw=1/p.pi.to_numpy(float); aw=1/a.pi.to_numpy(float)
        else:
            raise ValueError(method)
        py=p.label.to_numpy(float); ptop=p.in_top.to_numpy(float)
        num+=np.sum(pw*py*ptop); den+=np.sum(pw*py)
        m=len(a)
        if m:
            y=a.label.to_numpy(float); top=a.in_top.to_numpy(float)
            idx=rng.integers(0,m,size=(B,m))
            den+=np.sum((aw*y)[idx],axis=1)
            num+=np.sum((aw*y*top)[idx],axis=1)
    vals=np.divide(num,den,out=np.full(B,np.nan),where=den>0)
    vals=vals[np.isfinite(vals)]
    return tuple(np.quantile(vals,[.05,.95])) if len(vals) else (np.nan,np.nan)

def bootstrap_interval_reference(days,method='E2',B=BOOTSTRAPS,rng=None):
    """Slow reference, retained only for numerical regression tests."""
    if rng is None:rng=np.random.default_rng(0)
    vals=np.array([estimate(days,method,True,rng) for _ in range(B)])
    vals=vals[np.isfinite(vals)]
    return tuple(np.quantile(vals,[.05,.95])) if len(vals) else (np.nan,np.nan)

def bootstrap_seed(history, share, seed, t, W, method):
    key=f"{history}|{share}|{seed}|{t}|{W}|{method}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")

def released_cohorts(cohorts, day_index, window, delay=DELAY):
    """Release day = review day + delay, available on release day."""
    eligible=[(t,f) for t,f in cohorts if t+delay<=day_index]
    return [f for _,f in eligible[-window:]]

def run_dev(incidents, assignments, output, config, sanity_only=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(config).read_text()) if not isinstance(config,dict) else config
    features=config['available_feature_columns']
    if len(features)!=5:raise ValueError('Phase 1 requires the five manuscript predictors')
    df=pd.read_csv(incidents,dtype={c:'string' for c in features})
    df['ts']=pd.to_datetime(df.ts,utc=True);df['day']=df.ts.dt.strftime('%Y-%m-%d');df['y']=df.y.astype(int)

    if 'org_key' not in df:raise ValueError('Missing Phase 0 org_key')
    df['bucket']=df.org_key.map(organization_bucket)

    assignments=Path(assignments)
    if not assignments.is_file():raise FileNotFoundError('Frozen Phase 0 assignment CSV required: '+str(assignments))
    expected=pd.read_csv(assignments,usecols=['incident_key','bucket'],dtype={'incident_key':'string','bucket':int})
    observed=df[['incident_key','bucket']].merge(expected,on='incident_key',how='left',suffixes=('_computed','_frozen'),validate='one_to_one')
    if observed.bucket_frozen.isna().any() or not (observed.bucket_computed==observed.bucket_frozen).all():
        raise ValueError('Phase 0 frozen organization assignments disagree with incident data')
    if sanity_only:

        n=int(df[df.day.isin(EVAL_DAYS)&df.bucket.between(1,5)].shape[0])
        dump(output/'eval_pipeline_sanity.json',dict(status='PASS',evaluation_stream_rows_loaded=n,metrics_computed=False))
        return None
    dev=df[(df.bucket==0)&df.day.isin(EVAL_DAYS)].copy()
    if dev.empty:raise ValueError('No development-stream incidents')
    train=df[df.day<'2024-06-04'].copy()

    all_data=pd.concat([train,dev],ignore_index=True)
    X=feature_matrix(all_data,features,config['n_hash_features'])
    y=all_data.y.to_numpy(int);day=all_data.day.to_numpy(str)
    dev_start=len(train)
    daily={d:np.flatnonzero(day==d) for d in EVAL_DAYS}
    metrics=[]; trace=[]; targets=[]
    for history,cutoff in [('short','2024-06-03'),('expanded','2024-06-04')]:
      train_ids=np.flatnonzero(day[:dev_start]<cutoff)
      if len(np.unique(y[train_ids]))!=2:raise ValueError('Training history lacks both classes')
      base=model_factory('SGD_original');base.fit(X[train_ids],y[train_ids])
      for share in SHARES:
       for seed in SEEDS:
        from copy import deepcopy
        m=deepcopy(base);rng=np.random.default_rng(seed);queue=[];cohorts=[];true_cohorts=[]
        for t,d in enumerate(EVAL_DAYS):
          ready=[q for q in queue if q[0]<=t];queue=[q for q in queue if q[0]>t]
          if ready:
              indices=np.array([q[1] for q in ready],int)
              m.partial_fit(X[indices],y[indices],classes=np.array([0,1]))
          idx=daily[d]
          if not len(idx):raise ValueError('Empty development day '+d)
          scores=m.predict_proba(X[idx])[:,1]
          rows,truth=select_day(scores,y[idx],share,rng)
          for r in rows:
              global_idx=int(idx[r['index']]);queue.append((t+DELAY,global_idx))
              trace.append(dict(stream='dev',model_version_day=d,history=history,share=share,seed=seed,day=d,release_day=(pd.Timestamp(d)+pd.Timedelta(days=DELAY)).strftime('%Y-%m-%d'),incident_key_sha256=hashlib.sha256(str(all_data.incident_key.iloc[global_idx]).encode()).hexdigest(),**r))
          cohort=pd.DataFrame(rows);cohorts.append((t,cohort));true_cohorts.append((t,truth))
          targets.append(dict(history=history,share=share,seed=seed,day=d,**truth))
          for W in WINDOWS:
            available=released_cohorts(cohorts,t,W)
            eligible_truth=[v for j,v in true_cohorts if j+DELAY<=t][-W:]
            released_indices=[j for j,_ in cohorts if j+DELAY<=t][-W:]
            audit_count=sum(int((f.stratum=="audit").sum()) for f in available)
            audit_positives=sum(int(f.loc[f.stratum=="audit","label"].sum()) for f in available)
            if not available:continue
            released_first=EVAL_DAYS[released_indices[0]]
            released_last=EVAL_DAYS[released_indices[-1]]

            true_rec=sum(v['recall']*v['positives'] for v in eligible_truth)/sum(v['positives'] for v in eligible_truth)
            total_pos=sum(v['positives'] for v in eligible_truth)
            total_k=sum(v['k'] for v in eligible_truth)
            true_norm=true_rec/min(1,total_k/total_pos) if total_pos else np.nan
            last_truth=eligible_truth[-1]['recall']
            last_norm=eligible_truth[-1]['normalized']
            now_truth=truth['recall']
            now_norm=truth['normalized']
            for method in ('E0','E1','E2','E3'):
              point=estimate(available,method)
              if method=='E3':
                lo=hi=np.nan; target=np.nan
              else:
                brng=np.random.default_rng(bootstrap_seed(history,share,seed,t,W,method))
                lo,hi=bootstrap_interval(available,method,BOOTSTRAPS,brng)
                alo,ahi=(np.nan,np.nan) if method=='E0' else analytic_interval(available,method)
                target=true_rec
              metrics.append(dict(history=history,share=share,seed=seed,day=d,released_first_day=released_first,released_last_day=released_last,n_audit=audit_count,n_audit_positives=audit_positives,low_audit_positives=bool(audit_positives<5),W=W,estimator=method,estimate=point,target=target,T_pool=true_rec,T_last=last_truth,T_now=now_truth,T_pool_normalized=true_norm,T_last_normalized=last_norm,T_now_normalized=now_norm,bootstrap_low=lo,bootstrap_high=hi,analytic_low=alo if method!='E3' else np.nan,analytic_high=ahi if method!='E3' else np.nan))
    pd.DataFrame(trace).to_csv(output/'dev_review_trace.csv.gz',index=False,compression='gzip')
    pd.DataFrame(targets).to_csv(output/'dev_population_targets_EVALUATOR_ONLY.csv',index=False)
    raw=pd.DataFrame(metrics)
    raw.to_csv(output/'dev_estimator_daily.csv',index=False)
    grouped=[]
    for key,g in raw[raw.estimator.isin(['E0','E1','E2'])].groupby(['estimator','W','share','history']):
      for target_name in ('T_pool','T_last','T_now'):
        valid=g[['estimate',target_name]].replace([np.inf,-np.inf],np.nan).dropna()
        errors=valid.estimate-valid[target_name]
        row=dict(zip(['estimator','W','share','history'],key),target=target_name,n=len(errors),bias=float(errors.mean()),mae=float(errors.abs().mean()),rmse=float(np.sqrt(np.mean(errors**2))))
        for method in ('bootstrap','analytic'):
            low=g[f'{method}_low'];high=g[f'{method}_high'];ok=low.notna()&high.notna()&g[target_name].notna()
            row[f'{method}_coverage90']=float(((g[target_name][ok]>=low[ok])&(g[target_name][ok]<=high[ok])).mean()) if ok.any() else np.nan
            row[f'{method}_width90']=float((high[ok]-low[ok]).mean()) if ok.any() else np.nan
            ok_unflagged=ok & (~g.low_audit_positives)
            row[f'{method}_coverage90_unflagged']=float(((g[target_name][ok_unflagged]>=low[ok_unflagged])&(g[target_name][ok_unflagged]<=high[ok_unflagged])).mean()) if ok_unflagged.any() else np.nan
        row['n_low_audit_positives']=int(g.low_audit_positives.sum())
        grouped.append(row)
    summary=pd.DataFrame(grouped)
    summary.to_csv(output/'dev_estimator_metrics.csv',index=False)
    corr=[]
    lift=raw[raw.estimator=='E3']
    for (W,share,history),g in lift.groupby(['W','share','history']):
      for target in ('T_last_normalized','T_now_normalized'):
        valid=g[['estimate',target]].replace([np.inf,-np.inf],np.nan).dropna()
        corr.append(dict(W=W,share=share,history=history,target=target,n=len(valid),pearson_r=valid.estimate.corr(valid[target]) if len(valid)>2 else np.nan))
    pd.DataFrame(corr).to_csv(output/'dev_lift_correlations.csv',index=False)
    primary=summary[summary.target=='T_last']


    candidates=[]
    for W in WINDOWS:
        e2=primary[(primary.estimator=='E2')&(primary.W==W)]
        e0=primary[(primary.estimator=='E0')&(primary.W==W)]
        comparison=[]
        for share in SHARES:
            for history in ('short','expanded'):
                row2=e2[(e2.share==share)&(e2.history==history)]
                row0=e0[(e0.share==share)&(e0.history==history)]
                if len(row2)!=1 or len(row0)!=1:
                    raise ValueError('Missing share/history comparison')
                r2=row2.iloc[0];r0=row0.iloc[0]
                comparison.append(dict(W=W,share=share,history=history,e2_better=bool(r2.mae<r0.mae),e2_mae=float(r2.mae),e0_mae=float(r0.mae)))
        gate_mae=all(v['e2_better'] for v in comparison)
        constrained=e2[e2.share>=.10]
        gate_bias=bool(np.isfinite(constrained.bias).all() and (constrained.bias.abs()<=.02).all())
        for method in ('bootstrap','analytic'):
            cov=constrained[f'{method}_coverage90']
            gate_coverage=bool(np.isfinite(cov).all() and (cov>=.80).all())
            candidates.append(dict(W=W,interval_method=method,gate_bias=gate_bias,
                gate_coverage=gate_coverage,gate_e2_vs_e0=gate_mae,
                passing=bool(gate_bias and gate_coverage and gate_mae),
                mean_mae=float(e2.mae.mean()),mean_width=float(e2[f'{method}_width90'].mean()),
                max_abs_bias=float(constrained.bias.abs().max()),
                min_coverage=float(cov.min()) if cov.notna().any() else None))
    candidates_df=pd.DataFrame(candidates)
    candidates_df.to_csv(output/'dev_selection_candidates.csv',index=False)
    comparisons=[]
    for W in WINDOWS:
        for share in SHARES:
            for history in ('short','expanded'):
                r2=primary[(primary.estimator=='E2')&(primary.W==W)&(primary.share==share)&(primary.history==history)].iloc[0]
                r0=primary[(primary.estimator=='E0')&(primary.W==W)&(primary.share==share)&(primary.history==history)].iloc[0]
                comparisons.append(dict(W=W,share=share,history=history,e2_better=bool(r2.mae<r0.mae),e2_mae=float(r2.mae),e0_mae=float(r0.mae)))
    pd.DataFrame(comparisons).to_csv(output/'dev_e2_vs_e0.csv',index=False)
    passing=[c for c in candidates if c['passing']]
    chosen_candidate=min(passing,key=lambda c:(c['mean_mae'],c['W'],c['mean_width'])) if passing else None
    chosenW=chosen_candidate['W'] if chosen_candidate else None
    chosen_interval=chosen_candidate['interval_method'] if chosen_candidate else None
    passed=chosen_candidate is not None

    best_by_criterion={
        'bias':min(candidates,key=lambda c:(c['max_abs_bias'],c['W'],c['mean_width'])),
        'coverage':max(candidates,key=lambda c:(c['min_coverage'] if c['min_coverage'] is not None else -1,-c['W'],-c['mean_width'])),
        'mae':min(candidates,key=lambda c:(c['mean_mae'],c['W'],c['mean_width']))}
    freeze={'status':'FROZEN' if passed else 'BLOCKED','estimator':'E2','W':chosenW,
        'interval_method':chosen_interval,'audit_shares':list(SHARES),'delay_days':DELAY,
        'seeds':list(SEEDS),'selection_target':'T_last','diagnostic_targets':['T_pool','T_now'],
        'thresholds':{'e2_mae_strictly_less_than_e0_all_shares_both_histories':True,
            'max_abs_e2_bias_T_last_shares_ge_10pct':.02,
            'min_90pct_coverage_T_last_shares_ge_10pct':.80},
        'selection_order':['bias_and_coverage_at_all_shares_ge_10pct_both_histories',
            'E2_MAE_strictly_less_than_E0_at_all_shares_both_histories',
            'lowest_mean_E2_MAE_T_last','ties_smaller_W_then_narrower_interval'],
        'gate_e2_vs_e0':bool(chosen_candidate['gate_e2_vs_e0']) if passed else False,
        'gate_bias':bool(chosen_candidate['gate_bias']) if passed else False,
        'gate_coverage':bool(chosen_candidate['gate_coverage']) if passed else False,
        'candidates':candidates,'best_candidate_per_criterion_if_blocked':best_by_criterion if not passed else None,
        'scope':'development_only'}
    if passed:
        import datetime
        freeze['frozen_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        payload=json.dumps(freeze,sort_keys=True,separators=(',',':')).encode()
        freeze['configuration_sha256']=hashlib.sha256(payload).hexdigest()
        dump(output.parent.parent/'configuration'/'phase1_frozen.json',freeze)
    dump(output/'phase1_gate.json',freeze)
    report=['# Phase 1 development gate','',f"Status: **{freeze['status']}**",'',f"Selected W: {chosenW}; interval: {chosen_interval}; status: {freeze['status']}",'', '## T_last metrics (bias / MAE / coverage / width)', '', '|Estimator|Share|History|W|Bias|MAE|Coverage (bootstrap)|Width (bootstrap)|','|---|---:|---|---:|---:|---:|---:|---:|']
    for r in primary.itertuples():
        report.append(f'|{r.estimator}|{r.share:.0%}|{r.history}|{r.W}|{r.bias:.4f}|{r.mae:.4f}|{r.bootstrap_coverage90:.3f}|{r.bootstrap_width90:.4f}|')
    report+=['','## Candidate screening (all shares and both histories)', '', '|W|Interval|Bias gate|Coverage gate|E2 < E0 gate|Mean MAE|Mean width|', '|---:|---|---|---|---|---:|---:|']
    for c in candidates:
        report.append(f"|{c['W']}|{c['interval_method']}|{c['gate_bias']}|{c['gate_coverage']}|{c['gate_e2_vs_e0']}|{c['mean_mae']:.4f}|{c['mean_width']:.4f}|")
    if not passed:
        report+=['','## Best candidate per failed criterion (diagnostic only)', '']
        for name,c in best_by_criterion.items():
            report.append(f"- {name}: W={c['W']}, interval={c['interval_method']}, mean MAE={c['mean_mae']:.4f}, max |bias|={c['max_abs_bias']:.4f}, minimum coverage={c['min_coverage']}")
    report+=['','## Low-audit-positive coverage','', 'All-row coverage is used for the gate; unflagged-only coverage is reported in dev_estimator_metrics.csv.','', '## Deviations','None recorded; update separately if any occur.','']
    (output.parent.parent/'PHASE1_REPORT.md').write_text('\n'.join(report),encoding='utf8')
    return freeze

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--incidents',required=True);p.add_argument('--assignments',required=True);p.add_argument('--output',default='results/phase1');p.add_argument('--config',default='experiment_config.json');p.add_argument('--sanity-only',action='store_true')
    args=p.parse_args();print(run_dev(args.incidents,args.assignments,args.output,args.config,args.sanity_only))
