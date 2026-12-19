"""Fixed-holdout, online-model and fixed-review sensitivity.

Post hoc exploratory simulation, not an independently prospectively registered experiment.
The public GUIDE analyst grades are used by the online learner ONLY after a
simulated review and scheduled release; the evaluator alone sees all grades.
"""
from __future__ import annotations
import csv, gzip, hashlib, json, math, time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from .replay import feature_matrix, select_review, row_metrics, topk_measure
from .common import sha, dump

WARM_END='2024-06-03'; EVAL_START='2024-06-04'; EVAL_END='2024-06-17'
MODELS=('SGD_original','SGD_regularized','MultinomialNB')
HISTORIES=('short','expanded')
SEEDS=(11,23,47)
DELAYS=(1,)
BUDGET=.08; AUDIT_SHARE=.20; TOP_FRAC=.10


POLICIES={
 'priority_naive':('priority','dynamic',True),
 'priority_audit_naive':('priority_audit','dynamic',True),
 'frozen_priority':('priority','frozen',False),
 'fixed_priority_adaptive':('priority','frozen',True),
 'fixed_priority_audit_adaptive':('priority_audit','frozen',True),
 'fixed_priority_audit_frozen':('priority_audit','frozen',False),
 'random_naive':('random','dynamic',True),
 'frozen_random':('random','frozen',False)
}
COMPARISONS={
 'H1_review_gap_priority_minus_random':('priority_naive','random_naive','reviewed_minus_population_tpr'),
 'H2_adaptive_audit_minus_priority':('priority_audit_naive','priority_naive','recall_at_evaluation_budget'),
 'C1_update_effect_fixed_reviews':('fixed_priority_adaptive','frozen_priority','recall_at_evaluation_budget'),
 'C2_audit_effect_fixed_policy':('fixed_priority_audit_adaptive','fixed_priority_adaptive','recall_at_evaluation_budget'),
 'C3_feedback_selection_effect':('priority_naive','fixed_priority_adaptive','recall_at_evaluation_budget'),
 'C4_update_effect_random_reviews':('random_naive','frozen_random','recall_at_evaluation_budget'),
 'C5_frozen_audit_no_learning':('fixed_priority_audit_frozen','frozen_priority','recall_at_evaluation_budget'),
}

def model_factory(name):
    if name=='SGD_original':return SGDClassifier(loss='log_loss',alpha=1e-4,random_state=99,max_iter=300,tol=1e-3)
    if name=='SGD_regularized':return SGDClassifier(loss='log_loss',alpha=1e-3,random_state=99,max_iter=300,tol=1e-3)
    if name=='MultinomialNB':return MultinomialNB(alpha=1.0)
    raise ValueError(name)

def require_binary(y,idx,label):
    if len(idx)==0 or len(np.unique(y[idx]))<2:raise ValueError('Missing binary classes: '+label)

def auc_ap(y,p):
    return (float(roc_auc_score(y,p)) if np.unique(y).size==2 else float('nan'),
            float(average_precision_score(y,p)) if y.sum()>0 else float('nan'))

def group_stats(y,p,org_seen,eval_fraction=.1):
    rows=[]
    for g,mask in [('in_pre_June3_reference_warmup',org_seen),('not_in_pre_June3_reference_warmup',~org_seen)]:
        yy=y[mask];pp=p[mask]
        a,b=auc_ap(yy,pp) if len(yy) else (np.nan,np.nan)
        z=topk_measure(yy,pp,eval_fraction) if len(yy) else {'recall_at_evaluation_budget':np.nan,'topk_captured':0,'n_review':0}
        rows.append((g,int(mask.sum()),int(yy.sum()),a,b,float(z['recall_at_evaluation_budget']),int(z['topk_captured']),int(z['n_review'])))
    return rows

def validate_input(df,integrity,src):
    needed={'ts','y','incident_key','org_key','DetectorId','AlertTitle','Category','EntityType','EvidenceRole'}
    missing=needed-set(df)
    if missing:raise ValueError('Missing fields: '+str(sorted(missing)))

    digest=sha(src)
    if digest!=integrity.get('incident_file_sha256'):raise ValueError('Audited incident sample SHA-256 mismatch')
    if len(df)!=int(integrity['eligible_sampled_incidents']):raise ValueError('Audited incident count mismatch')
    if df.incident_key.duplicated().any():raise ValueError('Duplicate incident keys')
    if not set(df.y.astype(int).unique())=={0,1}:raise ValueError('Only binary GUIDE-derived TP outcome supported')
    ts=pd.to_datetime(df.ts,utc=True,errors='coerce',format='mixed')
    if ts.isna().any():raise ValueError('Invalid timestamps')
    days=ts.dt.strftime('%Y-%m-%d').to_numpy(str)
    y=df.y.to_numpy(int)
    short=np.flatnonzero(days<WARM_END)
    expanded=np.flatnonzero(days<EVAL_START)
    dev=np.flatnonzero((days>=WARM_END)&(days<EVAL_START))
    replay_days=pd.date_range(EVAL_START,pd.Timestamp(EVAL_END)-pd.Timedelta(days=1),freq='D').strftime('%Y-%m-%d').tolist()
    if len(short)<1000 or len(dev)<500 or len(replay_days)!=13:raise ValueError('Inadequate prior training or fixed evaluation partition')
    require_binary(y,short,'short train'); require_binary(y,expanded,'expanded train'); require_binary(y,dev,'development')
    for day in replay_days:
        if np.count_nonzero(days==day)<100:raise ValueError('Too few evaluation incidents for day '+day)
    if len(df)!=59019 and integrity.get('source_sha256')!='SOFTWARE_TEST_ONLY':
        raise ValueError('This particular Stage3 design expects the audited GUIDE sample (59,019 rows)')
    return days, y, {'short':short,'expanded':expanded},dev,replay_days,digest

def run(incidents,integrity_path,out):
    start=time.time();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    src=Path(incidents); integrity=json.loads(Path(integrity_path).read_text(encoding='utf8'))
    df=pd.read_csv(src,dtype={k:'string' for k in ['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']})
    days,y,trains,dev,replay_days,digest=validate_input(df,integrity,src)
    columns=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']
    X=feature_matrix(df,columns,32768)
    organization=df.org_key.astype(str).to_numpy()
    anchored_org=set(organization[trains['short']])
    config={'status':'POST_HOC_EXPLORATORY_FIXED_HOLDOUT','source_sample_sha256':digest,
            'source_csv_sha256':integrity.get('source_sha256'),'evaluation_days':replay_days,
            'histories':{'short':'timestamps before June 3, 2024',
                         'expanded':'timestamps before June 4, 2024; June 3 labels are part of source training, not an independent evaluation'},
            'development_day':'2024-06-03','models':list(MODELS),'seeds':list(SEEDS),'delays':list(DELAYS),
            'review_budget':BUDGET,'audit_share':AUDIT_SHARE,'evaluation_fraction':TOP_FRAC,
            'policies':{k:list(v) for k,v in POLICIES.items()},'comparisons':COMPARISONS,
            'feature_allowlist':columns,'forbidden_as_predictors':['org_key','y','ts','grade','incident_key'],
            'outcome_truth_firewall':'prequential scores before same-day review; only selected labels at t+1+delay are released',
            'organization_grouping':'Fixed organization groups from pre-June-3 reference warmup for every classifier and history; groups do not change when expanded training adds June 3',
            'not_claimed':'observational field causality, universal generalization, prospective registration or external replication',
            'device':'CPU_REFERENCE_SKLEARN'}
    dump(out/'Stage3_Frozen_Plan.json',config)
    metrics=[];groups=[];events=[]; initial=[]
    events_path=out/'Stage3_Selected_Events.csv.gz'
    with gzip.open(events_path,'wt',encoding='utf8',newline='',compresslevel=1) as ef:
      w=csv.writer(ef)
      w.writerow(['history','model','arm','seed','delay','day','t','sample_row_index','truth_for_evaluator','score_at_issue','propensity','is_random_audit','release_t'])
      for history in HISTORIES:
        train=trains[history]
        known_org=anchored_org
        for modelname in MODELS:
          print('Stage 3:',history,modelname,flush=True)
          base=model_factory(modelname).fit(X[train],y[train])


          dp=base.predict_proba(X[dev])[:,1]
          a,ap=auc_ap(y[dev],dp)
          initial.append(dict(history=history,model=modelname,n_training=len(train),
                   development_labels_in_training=(history=='expanded'),development_auroc=a,
                   development_ap=ap,development_brier=float(brier_score_loss(y[dev],dp))))

          idx_by_day={day:np.flatnonzero(days==day) for day in replay_days}
          frozen_by_day={day:base.predict_proba(X[idx])[:,1] for day,idx in idx_by_day.items()}
          groups_by_day={day:np.isin(organization[idx],list(known_org)) for day,idx in idx_by_day.items()}
          for seed in SEEDS:
            for delay in DELAYS:
              for arm,(selection,selector,adaptive) in POLICIES.items():
                rng=np.random.default_rng(seed)
                m=deepcopy(base);queue=[];released_total=0
                for t,day in enumerate(replay_days):
                    due=[z for z in queue if z[0]<=t]
                    queue=[z for z in queue if z[0]>t]
                    if adaptive and due:
                        ii=np.array([z[1] for z in due],dtype=int)
                        m.partial_fit(X[ii],y[ii],classes=np.array([0,1]))
                        released_total+=len(ii)
                    idx=idx_by_day[day]
                    p=frozen_by_day[day] if not adaptive else m.predict_proba(X[idx])[:,1]
                    fixedp=frozen_by_day[day] if selector=='frozen' else p
                    selected,prop,flags,k=select_review(selection,fixedp,BUDGET,AUDIT_SHARE,rng)
                    stats=row_metrics(y[idx],p,selected,TOP_FRAC)
                    a,ap=auc_ap(y[idx],p)
                    metrics.append(dict(history=history,model=modelname,arm=arm,seed=seed,delay=delay,
                        day=day,t=t,trained_on_released_labels=released_total,
                        released_this_day=len(due),n_random_audits=int(np.asarray(flags,dtype=np.int64).sum()),
                        auroc=a,average_precision=ap,**stats))
                    orgseen=groups_by_day[day]
                    for g,n,npos,ga,gap,grecall,cap,topn in group_stats(y[idx],p,orgseen):
                        groups.append(dict(history=history,model=modelname,arm=arm,seed=seed,delay=delay,day=day,
                            organization_group=g,n_incidents=n,n_tp=npos,auroc=ga,average_precision=gap,
                            within_group_recall_at_10pct=grecall,within_group_topk_captured=cap,within_group_topk_n=topn))
                    for j,prob,flag in zip(selected,prop,flags):
                        real=int(idx[int(j)]); release=t+1+int(delay)
                        w.writerow([history,modelname,arm,seed,delay,day,t,real,int(y[real]),
                                 format(float(p[int(j)]),'.17g'),format(float(prob),'.17g'),int(flag),release])
                        if adaptive:queue.append((release,real))
    perf=pd.DataFrame(metrics);group_df=pd.DataFrame(groups)
    perf.to_csv(out/'Stage3_Policy_Day_Performance.csv.gz',index=False,compression='gzip')
    group_df.to_csv(out/'Stage3_Organization_Group_Performance.csv.gz',index=False,compression='gzip')
    pd.DataFrame(initial).to_csv(out/'Stage3_Initial_Model_Diagnostics.csv',index=False)
    contrasts=[];days_out=[]
    for (history,model,delay),z in perf.groupby(['history','model','delay']):
      for key,(x1,x2,metric) in COMPARISONS.items():
        pivot=z.pivot(index=['day','seed'],columns='arm',values=metric)
        dayvals=(pivot[x1]-pivot[x2]).groupby(level='day').mean().sort_index()
        vals=dayvals.to_numpy(float)
        contrasts.append(dict(history=history,model=model,delay=delay,comparison=key,metric=metric,
          n_days=len(vals),mean_difference=float(vals.mean()),n_positive_days=int((vals>0).sum()),
          n_zero_days=int(np.isclose(vals,0).sum()),
          min_leave_one_day_out=float(min((vals.sum()-v)/(len(vals)-1) for v in vals)),
          max_leave_one_day_out=float(max((vals.sum()-v)/(len(vals)-1) for v in vals))))
        for day,v in dayvals.items():days_out.append(dict(history=history,model=model,delay=delay,comparison=key,day=day,difference=float(v)))
    pd.DataFrame(contrasts).to_csv(out/'Stage3_Matched_Comparisons.csv',index=False)
    pd.DataFrame(days_out).to_csv(out/'Stage3_Daily_Comparisons.csv',index=False)
    verification=verify(perf,group_df,events_path,y,days,organization,config)
    dump(out/'Stage3_Independent_Verification.json',verification)
    if verification['verdict']!='PASS':raise RuntimeError('Stage3 failed verification: '+str(verification['errors'][:5]))
    completed=dict(status='COMPLETE_EXPLORATORY',n_incidents=len(df),n_histories=len(HISTORIES),n_models=len(MODELS),
       n_policies=len(POLICIES),n_seeds=len(SEEDS),n_delays=len(DELAYS),n_evaluation_days=13,
       n_policy_day_records=len(perf),n_selection_records=verification['n_selection_records'],
       n_checks=verification['checks_total'],source_sha256=digest,
       scientific_status='EXPLORATORY_SAME_HOLDOUT_SENSITIVITY; NO INDEPENDENT DATASET VALIDATION',
       runtime_seconds=round(time.time()-start,2),gpu_used=False)
    dump(out/'Stage3_Completion_Report.json',completed)
    files=sorted(p for p in out.iterdir() if p.is_file())
    with open(out/'Stage3_SHA256_Manifest.csv','w',newline='',encoding='utf8') as f:
        writer=csv.writer(f);writer.writerow(['file','sha256','bytes'])
        for p in files:writer.writerow([p.name,sha(p),p.stat().st_size])
    return completed

def verify(perf,group_df,selected_log,y,days,org,plan):
    """Separate event-log audit based on original label, timestamp and grouping arrays."""
    failures=[];checks=0;n_selected=0
    def check(flag,what):
        nonlocal checks
        checks+=1
        if not bool(flag) and len(failures)<50:failures.append(what)
    keys=['history','model','arm','seed','delay','day']
    check(not perf[keys].duplicated().any(),'duplicated policy-day')
    check(len(perf)==len(HISTORIES)*len(MODELS)*len(POLICIES)*len(SEEDS)*len(DELAYS)*13,'incomplete policy-day grid')
    check(np.allclose(perf.recall_at_evaluation_budget,perf.topk_captured/perf.n_tp,equal_nan=True),'invalid population recall')
    check((perf.n_reviewed==np.ceil(perf.n_incidents*BUDGET)).all(),'review budget not maintained')
    g=perf.groupby(['history','model','seed','delay','day'])
    check((g.n_incidents.nunique()==1).all() and (g.n_tp.nunique()==1).all(),'unmatched within-history evaluation populations')
    q=perf.groupby(['model','arm','seed','delay','day'])
    check((q.n_incidents.nunique()==1).all() and (q.n_tp.nunique()==1).all(),'unmatched cross-history evaluation populations')
    check((perf[perf.arm.isin([name for name, spec in POLICIES.items() if not spec[2]])].trained_on_released_labels==0).all(),'frozen learner updated')
    check((perf.n_random_audits<=perf.n_reviewed).all(),'impossible random-audit count')

    gg=group_df.groupby(keys).agg(n=('n_incidents','sum'),pos=('n_tp','sum')).reset_index()
    m=perf.merge(gg,on=keys,validate='one_to_one')
    check((m.n_incidents==m.n).all() and (m.n_tp==m.pos).all(),'organization group count mismatch')

    records={tuple(getattr(q,k) for k in keys):q for q in perf.itertuples(index=False)}
    selected_group={};sched=defaultdict(int);seen_global={};selection_cache={}
    with gzip.open(selected_log,'rt',newline='',encoding='utf8') as f:
      reader=csv.DictReader(f)
      for r in reader:
        key=(r['history'],r['model'],r['arm'],int(r['seed']),int(r['delay']),r['day'])
        info=selected_group.setdefault(key,dict(count=0,pos=0,audit=0,seen=set()))
        pos=int(r['sample_row_index']); ty=int(r['truth_for_evaluator']); flag=int(r['is_random_audit'])
        n_selected+=1
        if True:
            check(0<=pos<len(y),'invalid selected-row index')
            check(ty==int(y[pos]),'incorrect selected label')
            check(days[pos]==r['day'],'incorrect selected-day label')
            check(int(r['release_t'])==int(r['t'])+1+int(r['delay']),'feedback event-time violation')
            check(0<float(r['propensity'])<=1,'invalid selection propensity')
        info['count']+=1;info['pos']+=ty;info['audit']+=flag
        if pos in info['seen'] and len(failures)<50:failures.append('duplicate review in same policy day')
        info['seen'].add(pos)
        if POLICIES[key[2]][2]:
            traj=key[:5];sched[traj+(int(r['release_t']),)]+=1
    check(len(selected_group)==len(perf),'incomplete selected-event groups')
    for key,v in selected_group.items():
        q=records.get(key)
        check(q is not None,'unexpected selected-event group')
        if q is None:continue
        check(v['count']==q.n_reviewed,'selected-event count mismatch')
        check(v['pos']==q.n_reviewed_tp,'selected-event true-positive mismatch')
        check(v['audit']==q.n_random_audits,'selected-event audit mismatch')

        selection_cache[key]=hashlib.sha256(np.sort(np.fromiter(v['seen'],dtype=np.int64)).tobytes()).hexdigest()
    for key,q in records.items():
        h,model,arm,seed,delay,day=key
        t=int(q.t)
        if POLICIES[arm][2]:
            due=sched[(h,model,arm,seed,delay,t)]
            prior=sum(v for (hh,mm,aa,ss,dd,rt),v in sched.items() if (hh,mm,aa,ss,dd)==(h,model,arm,seed,delay) and rt<=t)
            check(due==q.released_this_day,'label-release count mismatch')
            check(prior==q.trained_on_released_labels,'cumulative learning-label count mismatch')
        for adaptive,frozen in [('fixed_priority_adaptive','frozen_priority'),('random_naive','frozen_random')]:
            if arm==adaptive:
                check(selection_cache.get(key)==selection_cache.get((h,model,frozen,seed,delay,day)),
                      'fixed-review selected set mismatch '+arm)
    return dict(verdict='PASS' if not failures else 'FAIL',checks_total=checks,checks_passed=checks-len(failures),
                errors=failures,n_selection_records=n_selected,scope='CHECKS RAW SELECTED EVENT LABELS AND RELEASES; NO INDEPENDENT RE-TRAINING OR EXTERNAL VALIDATION')
