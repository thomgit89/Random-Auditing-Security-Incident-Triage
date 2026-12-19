"""Causal-label-access replay with evaluator-only ground truth and audit positivity."""
from copy import deepcopy
import math
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from .common import dump,sha


def feature_matrix(frame,features,n=32768):

    records=({k+'='+str(r[k]):1.0 for k in features} for _,r in frame.iterrows())
    return FeatureHasher(n_features=int(n),input_type='dict',alternate_sign=False).transform(records).tocsr()


def select_review(policy,p,n_budget,audit_share,rng):
    N=len(p);k=min(N,max(1,int(math.ceil(n_budget*N))))
    order=np.arange(N)
    if policy=='random':
        selected=rng.choice(N,k,replace=False)
        return selected,np.full(k,k/N),np.ones(k,dtype=np.uint8),k
    if policy.startswith('uncertainty'):order=np.lexsort((np.arange(N),abs(p-0.5)))
    else:order=np.lexsort((np.arange(N),-p))
    if not policy.endswith('_audit'):
        return order[:k],np.ones(k),np.zeros(k,dtype=np.uint8),k
    a=min(k-1,max(1,int(round(k*audit_share)))) if k>=2 else 0
    priority=order[:k-a]; pool=order[k-a:]
    audit=rng.choice(pool,a,replace=False) if a else np.array([],dtype=int)
    idx=np.r_[priority,audit]
    prop=np.r_[np.ones(len(priority)),np.full(len(audit),a/len(pool) if len(pool) else 1.)]
    flag=np.r_[np.zeros(len(priority),dtype=np.uint8),np.ones(len(audit),dtype=np.uint8)]
    return idx,prop,flag,k


def topk_measure(y,p,frac):
    n=len(y);k=min(n,max(1,int(math.ceil(frac*n))))
    top=np.lexsort((np.arange(n),-p))[:k]
    positives=int(y.sum()); captured=int(y[top].sum())
    return dict(n_review=k,n_positive=positives,topk_captured=captured,recall_at_evaluation_budget=(captured/positives if positives else float('nan')),precision_at_evaluation_budget=captured/k)


def row_metrics(y,p,selected,frac):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    pop_tpr=float(((p>=.5)&(y==1)).sum()/max(1,(y==1).sum())) if (y==1).any() else float('nan')
    rev_y=y[selected];rev_p=p[selected]
    reviewed_tpr=float(((rev_p>=.5)&(rev_y==1)).sum()/(rev_y==1).sum()) if (rev_y==1).any() else float('nan')
    return dict(n_incidents=len(y),n_tp=int(y.sum()),n_reviewed=len(selected),n_reviewed_tp=int(rev_y.sum()),population_tpr_at_half=pop_tpr,reviewed_tpr_at_half=reviewed_tpr,reviewed_minus_population_tpr=reviewed_tpr-pop_tpr if np.isfinite(reviewed_tpr) and np.isfinite(pop_tpr) else float('nan'),population_auc=roc_auc_score(y,p) if np.unique(y).size==2 else float('nan'),population_ap=average_precision_score(y,p) if (y==1).any() else float('nan'),**topk_measure(y,p,frac))


def get_splits(df,config):
    """Observed-data amendment: chronological UTC day boundaries, fixed before policy outcomes."""
    spec=config['temporal_protocol']
    if spec['block_unit'] != 'UTC_calendar_day':
        raise ValueError('Only UTC calendar day replay is supported in this amended package')
    ts=pd.to_datetime(df['ts'],utc=True,errors='coerce',format='mixed')
    if ts.isna().any(): raise ValueError('Incident timestamps missing/unparseable; refuse split')
    df['period']=ts.dt.strftime('%Y-%m-%d')
    warm_end=pd.Timestamp(spec['warmup_end_exclusive'],tz='UTC')
    dev_end=pd.Timestamp(spec['development_end_exclusive'],tz='UTC')
    replay_end=pd.Timestamp(spec['replay_end_exclusive'],tz='UTC')
    if not warm_end < dev_end < replay_end:
        raise ValueError('Invalid ordered UTC cutoffs')
    warm_periods=sorted(df.loc[ts<warm_end,'period'].unique())
    dev_periods=pd.date_range(warm_end,dev_end-pd.Timedelta(days=1),freq='D').strftime('%Y-%m-%d').tolist()
    replay_periods=pd.date_range(dev_end,replay_end-pd.Timedelta(days=1),freq='D').strftime('%Y-%m-%d').tolist()
    counts=df.groupby('period').size()
    minimum_days=int(spec['minimum_replay_days'])
    if len(replay_periods)<minimum_days:
        raise RuntimeError(f'Too few planned replay days: {len(replay_periods)} < {minimum_days}')
    thin=[(p,int(counts.get(p,0))) for p in replay_periods if int(counts.get(p,0)) < int(spec['minimum_incidents_per_replay_day'])]
    if thin:raise RuntimeError(f'Insufficient incidents in actual replay day(s): {thin}. Do not silently relax.')
    if not warm_periods:raise RuntimeError('No preceding warmup observations')
    return np.asarray(warm_periods),np.asarray(dev_periods),np.asarray(replay_periods)

def experiment(incidents_csv,out,config,smoke=False,device="cpu"):
    df=pd.read_csv(incidents_csv,dtype={c:'string' for c in config['available_feature_columns']})
    df['y']=df.y.astype(int)
    df['ts']=pd.to_datetime(df['ts'],utc=True,errors='coerce',format='mixed')
    periods_warm,periods_dev,periods_replay=get_splits(df,config)
    full_day_counts=df.groupby('period').agg(n_incidents=('y','size'),n_true_positive=('y','sum')).reset_index()
    excluded_late_count=int((df['ts'] >= pd.Timestamp(config['temporal_protocol']['replay_end_exclusive'],tz='UTC')).sum())
    df=df[df.period.isin(set(periods_warm)|set(periods_dev)|set(periods_replay))].copy().reset_index(drop=True)
    X=feature_matrix(df,config['available_feature_columns'],config['n_hash_features'])
    y=df.y.to_numpy(int);period=df.period.to_numpy(str)
    warm_idx=np.flatnonzero(np.isin(period,periods_warm)); dev_idx=np.flatnonzero(np.isin(period,periods_dev))
    limits=config['temporal_protocol']
    if len(warm_idx)<int(limits['minimum_warmup_incidents']) or len(dev_idx)<int(limits['minimum_development_incidents']) or np.unique(y[warm_idx]).size!=2:
        raise RuntimeError(f'Insufficient warmup/development data: warmup={len(warm_idx)}, development={len(dev_idx)}, required={limits["minimum_warmup_incidents"]}/{limits["minimum_development_incidents"]}')

    base=SGDClassifier(loss='log_loss',alpha=1e-4,random_state=99,max_iter=300,tol=1e-3)
    base.fit(X[warm_idx],y[warm_idx])
    seed_auc=float(roc_auc_score(y[dev_idx],base.predict_proba(X[dev_idx])[:,1])) if np.unique(y[dev_idx]).size==2 else float('nan')
    day_counts=full_day_counts
    day_counts['phase']=np.select([day_counts['period'].isin(periods_warm),day_counts['period'].isin(periods_dev),day_counts['period'].isin(periods_replay)],['warmup','development','replay'],default='excluded')
    day_counts.to_csv(Path(out)/'Temporal_Day_Distribution.csv',index=False)
    dump(Path(out)/'Frozen_Partitions.json',dict(temporal_amendment=config['temporal_protocol'],chronological_utc_days=dict(warmup=list(map(str,periods_warm)),development=list(map(str,periods_dev)),replay=list(map(str,periods_replay))),counts=dict(warmup=len(warm_idx),development=len(dev_idx),replay=int(np.isin(period,periods_replay).sum()),excluded_late=excluded_late_count),seed_development_auc=seed_auc,feature_allowlist=config['available_feature_columns'],note='Chronological split fixed from pre-policy timestamp density. Labels for the replay are evaluator-only except purchased, delayed feedback. Simulation, not observed investigation.'))

    if device != 'cpu':
        raise ValueError('This reference study uses CPU-only scikit-learn; no GPU implementation has been scientifically justified.')
    period_rows=[];selection=[];release=[];np.random.seed(0)


    trace_path=Path(out)/'raw_decision_predictions.csv.gz'
    trace_handle=gzip.open(trace_path,'wt',newline='',encoding='utf-8',compresslevel=5)
    trace_writer=csv.writer(trace_handle)
    trace_writer.writerow(['arm','seed','delay_periods','period','incident_key_hash','evaluation_label','model_score','selected_for_review','randomized_audit','in_evaluation_topk','model_predicts_tp_at_half'])
    for seed in config['seeds']:
      for delay in config['delays_in_replay_periods']:
       for arm in config['arms']:
        rng=np.random.default_rng(int(seed))
        m=deepcopy(base);queue=[];seen=0
        for t,w in enumerate(periods_replay):

            ready=[e for e in queue if e[0]<=t];queue=[e for e in queue if e[0]>t]
            if arm['update']!='frozen' and ready:
                rr=np.array([e[1] for e in ready],dtype=int); ww=np.array([e[2] for e in ready],dtype=float)
                if arm['update']=='naive': ww[:]=1.0
                else:
                    ww=np.minimum(ww,config['max_inverse_propensity_weight'])
                    ww=ww/np.mean(ww)
                m.partial_fit(X[rr],y[rr],classes=np.array([0,1]),sample_weight=ww)
                seen+=len(rr)
            idx=np.flatnonzero(period==w)
            if len(idx)==0:continue

            probs=m.predict_proba(X[idx])[:,1]
            si,prop,flags,k=select_review(arm['selection'],probs,config['review_fraction'],config['audit_fraction_of_review'],rng)
            metrics=row_metrics(y[idx],probs,si,config['evaluation_fraction'])

            evaluation_top=np.zeros(len(idx),dtype=np.int8)
            top_rank=np.lexsort((np.arange(len(idx)),-probs))[:metrics['n_review']]
            evaluation_top[top_rank]=1
            reviewed=np.zeros(len(idx),dtype=np.int8);reviewed[si]=1
            audit_mask=np.zeros(len(idx),dtype=np.int8);audit_mask[si]=flags
            for local in range(len(idx)):
                real=int(idx[local])
                trace_writer.writerow([arm['name'],int(seed),int(delay),str(w),hashlib.sha256(str(df.incident_key.iloc[real]).encode()).hexdigest(),int(y[real]),format(float(probs[local]),'.17g'),int(reviewed[local]),int(audit_mask[local]),int(evaluation_top[local]),int(probs[local]>=0.5)])
            audit_n=int(flags.sum())
            period_rows.append(dict(arm=arm['name'],selection_policy=arm['selection'],update_policy=arm['update'],seed=int(seed),delay_periods=int(delay),period=str(w),t=t,audit_count=audit_n,training_labels_seen=int(seen),labels_released_this_period=len(ready),**metrics))
            for j,pz,is_audit in zip(si,prop,flags):
                real=idx[int(j)];scheduled=t+1+int(delay)
                inv=1/max(float(pz),1e-15)
                if arm['update']!='frozen':queue.append((scheduled,real,inv))
                selection.append(dict(arm=arm['name'],seed=int(seed),delay_periods=int(delay),period=str(w),t=t,incident_key_sha256=hashlib.sha256(str(df.incident_key.iloc[real]).encode()).hexdigest(),selected_for_review=1,randomized_audit=int(is_audit),selection_probability=float(pz),label_released_period=scheduled,hidden_evaluation_label=int(y[real]),model_score=float(probs[int(j)])))
                release.append(dict(arm=arm['name'],seed=int(seed),delay_periods=int(delay),review_period=str(w),release_period=int(scheduled),was_released_within_replay=int(scheduled<len(periods_replay)),is_randomized_audit=int(is_audit)))
    trace_handle.close()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(period_rows).to_csv(out/'policy_period_performance.csv',index=False)
    pd.DataFrame(selection).to_csv(out/'feedback_selection_log.csv.gz',index=False,compression='gzip')
    pd.DataFrame(release).to_csv(out/'feedback_release_schedule.csv.gz',index=False,compression='gzip')
    dump(out/'Device_Integration_Report.json',dict(status='CPU_REFERENCE_SKLEARN',gpu_prediction_calls=0,note='Sklearn fit, online update and inference used CPU; GPU not required or enabled.'))
    return dict(n_policy_period_rows=len(period_rows),n_reviews_logged=len(selection),n_feedback_scheduled=len(release),decision_trace_sha256=sha(trace_path),n_warmup_active_days=len(periods_warm),n_development_days=len(periods_dev),n_replay_calendar_days=len(periods_replay),n_replay_days=int(len(set(period)&set(periods_replay))),seed_development_auc=seed_auc)
