"""Post-hoc scientific strengthening of GUIDE selective-feedback study.

All adaptation choices below are declared in STAGE2_FROZEN_PLAN.json. This module
never writes into or updates baseline results and never calls the original scorer
with future grades. Its output is exploratory and not an independent replication.
"""
from __future__ import annotations
import csv,gzip,hashlib,math
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier,LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from .replay import feature_matrix,select_review,row_metrics,topk_measure
from .common import dump,sha

SPLITS = {
 'reference':('2024-06-03','2024-06-04','2024-06-17'),
 'later_A':('2024-06-04','2024-06-05','2024-06-17'),
 'later_B':('2024-06-05','2024-06-06','2024-06-17')
}
MODELS=['SGD_original','SGD_regularized','LogisticRegression','MultinomialNB']
ORIGINAL_ARMS = [
 ('random_naive','random','naive'),('priority_naive','priority','naive'),
 ('priority_audit_naive','priority_audit','naive'),('priority_audit_ipw','priority_audit','ipw'),
 ('uncertainty_naive','uncertainty','naive'),('uncertainty_audit_naive','uncertainty_audit','naive'),
 ('frozen_priority','priority','frozen')]
EXTRA_CONTROL=('frozen_random','random','frozen')


def make_model(name):
    if name=='SGD_original':return SGDClassifier(loss='log_loss',alpha=1e-4,random_state=99,max_iter=300,tol=1e-3)
    if name=='SGD_regularized':return SGDClassifier(loss='log_loss',alpha=1e-3,random_state=99,max_iter=300,tol=1e-3)
    if name=='LogisticRegression':return LogisticRegression(C=1.0,solver='liblinear',max_iter=1000,random_state=99)
    if name=='MultinomialNB':return MultinomialNB(alpha=1.0)
    raise ValueError(name)


def split_indices(period,y,cutoffs,min_train=100,min_dev=100,min_replay_days=3):
    train_end,dev_end,replay_end=cutoffs
    warm=np.flatnonzero(period<train_end)
    dev=np.flatnonzero((period>=train_end)&(period<dev_end))
    days=pd.date_range(dev_end, pd.Timestamp(replay_end)-pd.Timedelta(days=1),freq='D').strftime('%Y-%m-%d').tolist()
    replay=np.flatnonzero((period>=dev_end)&(period<replay_end))
    if not len(days)>=min_replay_days:raise ValueError('Too few evaluation days')
    if len(warm)<min_train or len(dev)<min_dev:raise ValueError('Too few train/development incidents')
    if len(np.unique(y[warm]))<2 or len(np.unique(y[dev]))<2:raise ValueError('Both labels required in train and development')
    if not np.all([np.count_nonzero(period==d)>0 for d in days]):raise ValueError('Empty evaluation day')
    return warm,dev,replay,days


def metrics(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    result=topk_measure(y,p,.1)
    return dict(auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else float('nan'),
                average_precision=float(average_precision_score(y,p)) if y.sum() else float('nan'),
                brier=float(brier_score_loss(y,p)),
                recall_at_10pct=float(result['recall_at_evaluation_budget']))


def review_select(which,score,budget,share,rng):
    if which.endswith('_audit') and share==0:
        which=which[:-6]
    return select_review(which,score,budget,share,rng)


def simulate(X,y,period,ids,base,splitname,scenario,budget,share,delays,seeds,arms,
             max_weight=20.0,selection_writer=None):
    out=[]
    for seed in seeds:
      for delay in delays:
        for arm_name,selection_name,update in arms:
          rng=np.random.default_rng(int(seed))
          model=deepcopy(base)
          queue=[];seen=0
          for t,day in enumerate(ids):
            released=[record for record in queue if record[0]<=t]
            queue=[record for record in queue if record[0]>t]
            if update!='frozen' and released:
                obs=np.fromiter((e[1] for e in released),dtype=int)
                weights=np.fromiter((e[2] for e in released),dtype=float)
                if update=='naive':weights[:]=1
                else:
                    weights=np.minimum(weights,max_weight)
                    weights=weights/np.mean(weights)
                model.partial_fit(X[obs],y[obs],classes=np.array([0,1]),sample_weight=weights)
                seen+=len(obs)
            indexes=np.flatnonzero(period==day)
            p=model.predict_proba(X[indexes])[:,1]
            selected,prop,flags,budget_n=review_select(selection_name,p,budget,share,rng)
            met=row_metrics(y[indexes],p,selected,.1)
            out.append(dict(split=splitname,scenario=scenario,arm=arm_name,seed=seed,delay_periods=delay,
                      day=day,t=t,review_budget=budget,audit_share=share,training_labels_seen=seen,
                      labels_released_this_period=len(released),audit_count=int(np.asarray(flags,dtype=np.int64).sum()),**met))
            for j,prob,flag in zip(selected,prop,flags):
                release=t+1+int(delay)
                real=indexes[int(j)]
                if update!='frozen':queue.append((release,real,1./max(float(prob),1e-15)))
                if selection_writer is not None:
                    selection_writer.writerow([splitname,scenario,arm_name,seed,delay,day,t,
                       int(real), int(y[real]),
                       float(p[int(j)]),float(prob),int(flag),release])
    return out


def report_organizations(df,period):

    records=[]
    for name,cutoffs in SPLITS.items():
        a,b,c=cutoffs
        for phase,mask in [('warmup',period<a),('development',(period>=a)&(period<b)),('replay',(period>=b)&(period<c))]:
            part=df.loc[mask]
            n=len(part)
            freq=part.org_key.value_counts()
            records.append(dict(split=name,phase=phase,n_incidents=n,n_organizations=len(freq),
                top_1_org_fraction=float(freq.head(1).sum()/n),top_10_org_fraction=float(freq.head(10).sum()/n),
                org_hhi=float(((freq/n)**2).sum()),positive_prevalence=float(part.y.mean())))
        warm_org=set(df.loc[period<a,'org_key']); rep_org=set(df.loc[(period>=b)&(period<c),'org_key'])
        records[-1]['organizations_seen_in_warmup_share_of_replay_orgs']=len(warm_org&rep_org)/max(1,len(rep_org))
    return pd.DataFrame(records)


def paired_effects(f):
    rows=[]
    compare=[('H1_review_gap_priority_minus_random','priority_naive','random_naive','reviewed_minus_population_tpr'),
             ('H2_recall_audit_minus_priority','priority_audit_naive','priority_naive','recall_at_evaluation_budget'),
             ('H3_frozen_random_minus_adaptive_random','frozen_random','random_naive','recall_at_evaluation_budget'),
             ('H4_adaptive_random_minus_frozen_random','random_naive','frozen_random','recall_at_evaluation_budget')]
    daily=[]
    for (split,scenario,delay), group in f.groupby(['split','scenario','delay_periods']):
      for key,a,b,m in compare:
        if a not in group.arm.unique() or b not in group.arm.unique():continue
        q=group.pivot(index=['day','seed'],columns='arm',values=m)
        z=q[[a,b]].dropna();d=(z[a]-z[b]).groupby(level=0).mean().sort_index()
        if len(d)==0:continue
        days=d.to_numpy(float)
        row=dict(split=split,scenario=scenario,delay_periods=delay,contrast=key,metric=m,
                 n_days=len(days),n_seed_day_pairs=len(z),mean_difference=float(days.mean()),
                 min_leave_one_day_out=float(min((days.sum()-x)/(len(days)-1) for x in days)) if len(days)>1 else np.nan,
                 max_leave_one_day_out=float(max((days.sum()-x)/(len(days)-1) for x in days)) if len(days)>1 else np.nan,
                 n_positive_daily_effects=int(sum(days>0)),
                 n_zero_daily_effects=int(sum(np.isclose(days,0))),
                 positive_direction_only=bool(np.all(days>=0)))
        rows.append(row)
        daily.extend([dict(split=split,scenario=scenario,delay_periods=delay,contrast=key,day=day,difference=float(val)) for day,val in d.items()])
    return pd.DataFrame(rows),pd.DataFrame(daily)


def validate_stage2(f,cfg,prior_hash,incidents_path):
    errors=[]; checks=[]
    def ck(expr,label):checks.append({'check':label,'passed':bool(expr)})
    ck(sha(incidents_path)==prior_hash,'exact_prior_incident_sample_sha256')
    ck(len(f)>0 and f[['split','scenario','arm','seed','delay_periods','day']].duplicated().sum()==0,'unique_policy_day_keys')
    ck((f.n_reviewed<=f.n_incidents).all(),'review_budget_not_exceeded')
    ck((f.audit_count<=f.n_reviewed).all(),'audit_within_total_reviews')
    ck(np.allclose(f.recall_at_evaluation_budget,f.topk_captured/f.n_tp,equal_nan=True),'recalculate_recall')
    ck((f.n_tp<=f.n_incidents).all(),'positive_counts_valid')
    ck(f[(f.arm.str.startswith('frozen'))].training_labels_seen.eq(0).all(),'frozen_controls_do_not_train')
    for split,group in f.groupby('split'):
        for scenario,subset in group.groupby('scenario'):
            expected=len(cfg['seeds'])*len(subset.delay_periods.unique())*len(subset.arm.unique())*len(subset.day.unique())
            ck(len(subset)==expected,f'{split}_{scenario}_complete_grid')
            q=subset.groupby(['seed','delay_periods','day']).agg(nmin=('n_incidents','min'),nmax=('n_incidents','max'),pmin=('n_tp','min'),pmax=('n_tp','max'))
            ck((q.nmin==q.nmax).all() and (q.pmin==q.pmax).all(),f'{split}_{scenario}_matched_population')
            if scenario=='reference':
                ck(set(subset.arm.unique())==set(a[0] for a in ORIGINAL_ARMS+[EXTRA_CONTROL]),f'{split}_reference_policy_list')
    return dict(verdict='PASS' if all(x['passed'] for x in checks) else 'FAIL',
                checks_passed=sum(x['passed'] for x in checks),checks_total=len(checks),
                failed_checks=[x for x in checks if not x['passed']],
                scope='SUMMARY_AND_DESIGN_CONSISTENCY_ONLY; original baseline trace independently verified separately')


def verify_selected_log(path,performance,y,period):
    """Independent streaming selected-event audit without trusting summaries.

    Recomputes reviewed counts/positive counts and exact delayed feedback counts.
    The full incident-level prediction trace remains in the original baseline run.
    """
    from collections import defaultdict
    stats=defaultdict(int); failures=[]; nchecks=0
    detail={(r.split,r.scenario,r.arm,int(r.seed),int(r.delay_periods),r.day):r for r in performance.itertuples(index=False)}
    schedules=defaultdict(int);selected_digest={}
    old_key=None; seen=set();seen_tp=0;naudit=0;n=0
    def finish(key):
        nonlocal nchecks
        if key is None:return
        split,scenario,arm,seed,delay,day=key
        row=detail.get(key)
        if row is None:failures.append('Selected log contains an unknown policy-day key')
        else:
            nchecks+=3
            if n!=int(row.n_reviewed):failures.append('Review count mismatch '+str(key))
            if seen_tp!=int(row.n_reviewed_tp):failures.append('Reviewed TP mismatch '+str(key))
            if naudit!=int(row.audit_count):failures.append('Audit count mismatch '+str(key))
            t=int(row.t)
            traj=(split,scenario,arm,seed,delay)
            due=schedules.get(traj+(t,),0)
            cumulative=sum(v for k,v in schedules.items() if k[:5]==traj and k[5]<=t)
            nchecks+=2
            if not arm.startswith('frozen') and due!=int(row.labels_released_this_period):failures.append('Released-label count mismatch '+str(key))
            if arm.startswith('frozen'):
                if row.training_labels_seen!=0:failures.append('Frozen model updated '+str(key))
            elif cumulative!=int(row.training_labels_seen):failures.append('Training-label count mismatch '+str(key))
            if scenario.endswith('audit_00') and '_audit' in arm:
                nchecks+=1
                if naudit!=0:failures.append('Zero-audit scenario bought audit cases '+str(key))
        import hashlib
        selected_digest[key]=hashlib.sha256('|'.join(map(str,sorted(seen))).encode()).hexdigest()
    with gzip.open(path,'rt',encoding='utf-8',newline='') as fd:
      for row in csv.DictReader(fd):
        key=(row['split'],row['scenario'],row['arm'],int(row['seed']),int(row['delay_periods']),row['day'])
        if old_key!=key:
            finish(old_key)
            old_key=key;seen=set();n=0;seen_tp=0;naudit=0
        token=int(row['sample_row_index'])
        if token in seen:failures.append('Duplicate selected incident '+str(key))
        if not 0<=token<len(y) or (0<=token<len(y) and int(row['evaluation_label'])!=int(y[token])):
            if len(failures)<50:failures.append('Selected label mismatches exact incident source '+str(key))
        if 0<=token<len(y) and period[token]!=row['day']:
            if len(failures)<50:failures.append('Selected incident date differs from decision day '+str(key))
        seen.add(token);n+=1;seen_tp+=int(row['evaluation_label']);naudit+=int(row['randomized_audit'])
        t=int(row['t']);delay=int(row['delay_periods']);scheduled=int(row['release_t'])
        if scheduled!=t+1+delay and len(failures)<50:failures.append('Invalid label release '+str(key))
        p=float(row['selection_probability'])
        if not 0<p<=1 and len(failures)<50:failures.append('Invalid selection propensity '+str(key))
        schedules[key[:5]+(scheduled,)]+=1
    finish(old_key)
    for key,digest in selected_digest.items():
        split,scenario,arm,seed,delay,day=key
        if arm=='random_naive':
            other=(split,scenario,'frozen_random',seed,delay,day)
            nchecks+=1
            if selected_digest.get(other)!=digest:failures.append('Random and frozen random unmatched review sets '+str(other))
    nchecks+=1
    if len(selected_digest)!=len(performance):failures.append('Selected log missing or unexpected policy-day groups')
    report=dict(verdict='PASS' if not failures else 'FAIL',checks_total=nchecks,checks_passed=nchecks-len(failures),failed_checks=failures[:40],n_selected_reviews=sum(schedules.values()),n_policy_days=len(selected_digest))
    return report

def run(incidents,out,original_integrity,config,smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(incidents,dtype={c:'string' for c in config['available_feature_columns']})
    df['y']=df.y.astype(int);df['ts']=pd.to_datetime(df.ts,utc=True)
    period=df.ts.dt.strftime('%Y-%m-%d').to_numpy(str)
    y=df.y.to_numpy(int)
    X=feature_matrix(df,config['available_feature_columns'],config['n_hash_features'])
    cfg={'seeds':[11,23,47],'delays':[0,1,3],
         'budget_grid':[.04,.08,.12],'audit_grid':[0.,.2,.4],
         'splits':SPLITS,'models':MODELS,
         'scope':'EXPLORATORY_POST_HOC_ROBUSTNESS_NOT_CONFIRMATORY',
         'audit_delay':1,'classifier_diagnostic_selection':'development_only_ap_and_auc; do not cherry-pick test outcomes',
         'source_incident_sha256':original_integrity['incident_file_sha256'],
         'data_source_sha256':original_integrity['source_sha256'],
         'dataset_hash_modulo':12,'gpu_used':False}
    if smoke:
        cfg.update(seeds=[11,23],delays=[1],budget_grid=[.04,.08],audit_grid=[0.,.2])

        cfg['splits']={'test':('2024-06-03','2024-06-04','2024-06-09')}
    dump(out/'STAGE2_FROZEN_PLAN.json',cfg)
    model_diagnostics=[];split_summary=[];replays=[]
    organization=report_organizations(df,period) if not smoke else pd.DataFrame()
    if not smoke:organization.to_csv(out/'Stage2_Organization_Dependence.csv',index=False)
    selection_trace=out/'Stage2_Selected_Decisions.csv.gz'
    handle=gzip.open(selection_trace,'wt',encoding='utf-8',newline='',compresslevel=1)
    writer=csv.writer(handle)
    writer.writerow(['split','scenario','arm','seed','delay_periods','day','t','sample_row_index','evaluation_label','model_score','selection_probability','randomized_audit','release_t'])
    for name,cut in cfg['splits'].items():
        warm,dev,replay,days=split_indices(period,y,cut,min_train=100 if smoke else 1000,min_dev=100 if smoke else 500,min_replay_days=5 if smoke else 11)
        split_summary.append(dict(split=name,warmup=len(warm),development=len(dev),replay=len(replay),n_replay_days=len(days),
           warmup_prevalence=float(y[warm].mean()),development_prevalence=float(y[dev].mean()),replay_prevalence=float(y[replay].mean()),
           first_replay_day=days[0],last_replay_day=days[-1],
           n_replay_organizations=int(df.iloc[replay].org_key.nunique()),n_warmup_organizations=int(df.iloc[warm].org_key.nunique())))
        for model_name in MODELS:
            model=make_model(model_name).fit(X[warm],y[warm])
            diag=dict(split=name,model=model_name,train_count=len(warm),development_count=len(dev),
                      development_positive_prevalence=float(y[dev].mean()),
                      **{('development_'+k):v for k,v in metrics(y[dev],model.predict_proba(X[dev])[:,1]).items()})

            diag.update({('frozen_replay_'+k):v for k,v in metrics(y[replay],model.predict_proba(X[replay])[:,1]).items()})
            model_diagnostics.append(diag)
        base=make_model('SGD_original').fit(X[warm],y[warm])
        replays.extend(simulate(X,y,period,days,base,name,'reference',.08,.2,cfg['delays'],cfg['seeds'],ORIGINAL_ARMS+[EXTRA_CONTROL],selection_writer=writer))
        if name=='reference' or name=='test':
            for budget in cfg['budget_grid']:
                for audit in cfg['audit_grid']:

                    scenario='budget_{:02d}_audit_{:02d}'.format(int(round(budget*100)),int(round(audit*100)))
                    replays.extend(simulate(X,y,period,days,base,name,scenario,budget,audit,[cfg['audit_delay']],cfg['seeds'],ORIGINAL_ARMS+[EXTRA_CONTROL],selection_writer=writer))
    handle.close()
    pd.DataFrame(model_diagnostics).to_csv(out/'Stage2_Classifier_Adequacy.csv',index=False)
    pd.DataFrame(split_summary).to_csv(out/'Stage2_Temporal_Splits.csv',index=False)
    f=pd.DataFrame(replays)
    f.to_csv(out/'Stage2_Policy_Day_Performance.csv.gz',index=False,compression='gzip')
    effects,daily=paired_effects(f)
    effects.to_csv(out/'Stage2_Paired_Effects.csv',index=False)
    daily.to_csv(out/'Stage2_Daily_Effects.csv',index=False)
    chk=validate_stage2(f,cfg,original_integrity['incident_file_sha256'],incidents)
    trace_check=verify_selected_log(selection_trace,f,y,period)
    chk['selection_log_audit']=trace_check
    chk['checks_total']+=trace_check['checks_total']
    chk['checks_passed']+=trace_check['checks_passed']
    if trace_check['verdict']!='PASS':
        chk['verdict']='FAIL'
        chk['failed_checks'].extend(trace_check['failed_checks'])


    dump(out/'Stage2_Verification_Report.json',chk)
    if chk['verdict']!='PASS':raise RuntimeError('Stage 2 internal verification failed: '+str(chk['failed_checks']))
    result=dict(analysis_status='COMPLETE_EXPLORATORY_STAGE2',
         used_original_guide_evidence=not smoke,source_incident_sha256=sha(incidents),
         n_incidents=len(df),n_classifier_diagnostics=len(model_diagnostics),
         n_policy_day_rows=len(f),n_policy_trajectories=len(f[['split','scenario','arm','seed','delay_periods']].drop_duplicates()),
         n_temporal_splits=len(cfg['splits']),verification_checks_passed=chk['checks_passed'],
         verification_checks_total=chk['checks_total'],
         scientific_status='NOT_CONFIRMED; no external validation or causal proof; retrospective sensitivity',
         baseline_results_mutated=False)
    dump(out/'Stage2_Completion_Report.json',result)
    return result
