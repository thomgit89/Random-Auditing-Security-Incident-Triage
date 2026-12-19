"""Final non-confirmatory validation checks for the fixed-holdout experiment.

Uses existing genuine incident sample, Stage 3 outcomes, no modifications to previous runs.
No external replication is claimed or fabricated.
"""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from research.stage3 import model_factory, MODELS, COMPARISONS, WARM_END, EVAL_START, EVAL_END
from research.replay import feature_matrix

FEATURES=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']
SEEDS=(11,23,47)

def filehash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify_existing_manifest(stage3_dir):
    """Check stored artifact bytes; this does not reexecute Stage3 training."""
    manifest=stage3_dir/'Stage3_SHA256_Manifest.csv'
    if not manifest.exists():raise FileNotFoundError('Stage3 source manifest missing')
    rows=list(csv.DictReader(manifest.open(encoding='utf8',newline='')))
    if len(rows)<9:raise ValueError('Stage3 SHA256 manifest unexpectedly short')
    for item in rows:

        name=item['file'];candidate=stage3_dir/name
        if candidate.name!=name or not candidate.is_file():raise ValueError('Unsafe or missing manifest entry: '+name)
        if filehash(candidate)!=item['sha256'] or candidate.stat().st_size!=int(item['bytes']):
            raise ValueError('Stage3 SHA256/size check failed: '+name)
    return len(rows)

def scored(y,prob):
    a=float(roc_auc_score(y,prob)) if len(set(y))==2 else float('nan')
    ap=float(average_precision_score(y,prob)) if sum(y)>0 else float('nan')
    b=float(brier_score_loss(y,prob))
    n=len(y); k=max(1,math.ceil(n*.1))
    positions=np.lexsort((np.arange(n),-np.asarray(prob)))[:k]
    recall=float(np.asarray(y)[positions].sum()/sum(y)) if sum(y)>0 else float('nan')
    return {'auroc':a,'average_precision':ap,'brier':b,'recall_at_top10pct':recall}

def gate_external_report():
    return [
        dict(name='GUIDE',source='https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction',
             classification='REFERENCE_ONLY',label_origin='Analyst-assigned incident grades in published dataset',
             evidence_unit='Incident after deduplication',
             finding='No longer independent of proposal model-selection and exploratory changes'),
        dict(name='WitFoo Precinct6 v2.1 signals',source='https://huggingface.co/datasets/witfoo/precinct6-cybersecurity',
             classification='PROXY_ONLY_NOT_DIRECT_REPLICATION',label_origin='Primarily automated incident correlation / rule-derived labels; analyst verdicts scarce',
             evidence_unit='Security telemetry signal, not GUIDE investigation case',
             finding='Separate proxy-outcome stress test possible; label semantics and unit differ, live capture about six days'),
        dict(name='SALAD-SOC',source='https://github.com/nutthakorn7/SALAD-SOC',
             classification='PROXY_ONLY_NOT_DIRECT_REPLICATION',label_origin='Derived labels/triage decisions from CIC-IDS2017 and UNSW-NB15, not directly observed analyst verdicts',
             evidence_unit='Derived alert/flow',
             finding='Potential auxiliary classification benchmark; no equivalent analyst-feedback chronology established')]

def check_policy_key(perf):
    cols=['history','model','arm','seed','delay','day']
    if perf[cols].duplicated().any():raise ValueError('Duplicate Stage3 policy key')
    histories=['short','expanded'];days=pd.date_range(EVAL_START,'2024-06-16').strftime('%Y-%m-%d').tolist()
    plans={'priority_naive','priority_audit_naive','frozen_priority','fixed_priority_adaptive','fixed_priority_audit_adaptive','fixed_priority_audit_frozen','random_naive','frozen_random'}
    expected=len(histories)*len(MODELS)*len(SEEDS)*len(days)*len(plans)
    if len(perf)!=expected:raise ValueError(f'Stage3 policy rows: {len(perf)} expected {expected}')
    for (_,_,_,_,day),z in perf.groupby(['history','model','seed','delay','day']):
        if set(z.arm)!=plans:raise ValueError('Missing policy for '+str(day))
    if not np.allclose(perf.recall_at_evaluation_budget,perf.topk_captured/perf.n_tp,atol=1e-12):
        raise ValueError('Stage3 population recall inconsistent with selected topk counts')
    if not (perf.n_reviewed==np.ceil(perf.n_incidents*.08)).all():raise ValueError('Stage3 review-budget violation')
    if not set(perf.delay.unique())=={1}:raise ValueError('Unexpected Stage3 delay')
    return expected

def rederive_effects(perf,stage3_report):
    records=[];counts=0
    for (history,model,delay),z in perf.groupby(['history','model','delay']):
        for name,(first,second,metric) in COMPARISONS.items():
            pivot=z.pivot(index=['day','seed'],columns='arm',values=metric)
            dd=(pivot[first]-pivot[second]).groupby(level='day').mean().sort_index()
            original=stage3_report[(stage3_report.history==history)&(stage3_report.model==model)&(stage3_report.delay==delay)&(stage3_report.comparison==name)]
            if len(original)!=1:raise ValueError('Stage3 comparison missing / duplicate '+str((history,model,name)))
            err=abs(dd.mean()-float(original.iloc[0].mean_difference))
            if err>1e-12:raise ValueError(f'Stage3 comparison mismatch: {name}; error={err}')
            counts+=1
            records.append(dict(history=history,model=model,delay=delay,comparison=name,metric=metric,n_calendar_days=len(dd),
                mean_difference=float(dd.mean()),n_positive_days=int((dd>1e-12).sum()),n_negative_days=int((dd< -1e-12).sum()),
                n_zero_days=int((np.abs(dd)<=1e-12).sum()),min_leave_one_day_out=float(min(np.delete(dd.to_numpy(),i).mean() for i in range(len(dd)))),
                max_leave_one_day_out=float(max(np.delete(dd.to_numpy(),i).mean() for i in range(len(dd))))))
    return pd.DataFrame(records),counts

def run(sample,integrity,stage3_dir,out):
    sample=Path(sample);integrity=Path(integrity);stage3_dir=Path(stage3_dir);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    log=json.loads(integrity.read_text(encoding='utf8'))
    digest=filehash(sample)
    if digest!=log['incident_file_sha256']:raise ValueError('Genuine sampled incident SHA-256 mismatch')
    src=stage3_dir/'Stage3_Completion_Report.json'
    vr=stage3_dir/'Stage3_Independent_Verification.json'
    if not src.exists() or not vr.exists():raise FileNotFoundError('Missing Stage3 verification files')
    manifest_count=verify_existing_manifest(stage3_dir)
    completion=json.loads(src.read_text(encoding='utf8')); prior=json.loads(vr.read_text(encoding='utf8'))
    if completion['source_sha256']!=digest or completion['status']!='COMPLETE_EXPLORATORY' or prior['verdict']!='PASS':
        raise ValueError('Stage3 source or verification result does not match the authentic sample')
    df=pd.read_csv(sample,dtype={col:'string' for col in FEATURES})
    if len(df)!=int(log['eligible_sampled_incidents']):raise ValueError('Incident count inconsistent')
    if df.incident_key.duplicated().any():raise ValueError('Incident identifiers duplicate')
    days=pd.to_datetime(df.ts,utc=True,format='mixed',errors='coerce').dt.strftime('%Y-%m-%d').to_numpy(str)
    if pd.isna(days).any():raise ValueError('Missing timestamp')
    y=df.y.astype(int).to_numpy()
    if set(np.unique(y))!={0,1}:raise ValueError('Nonbinary or single-class labels')
    short=np.flatnonzero(days<WARM_END); dev=np.flatnonzero((days>=WARM_END)&(days<EVAL_START)); expanded=np.flatnonzero(days<EVAL_START)
    held=np.flatnonzero(days==EVAL_START)
    expected={'short':1295,'expanded':6163,'development':4868}
    if {k:len(v) for k,v in [('short',short),('expanded',expanded),('development',dev)]}!=expected:
        raise ValueError('Temporal partition counts do not match anchored GUIDE protocol')
    if len(held)<100 or len(np.unique(y[held]))!=2:raise ValueError('Insufficient independent heldout day data')
    X=feature_matrix(df,FEATURES,32768)
    prior_diagnostics=pd.read_csv(stage3_dir/'Stage3_Initial_Model_Diagnostics.csv')
    diagnostics=[]
    for history,tr in [('short',short),('expanded',expanded)]:
        for model in MODELS:
            mdl=model_factory(model).fit(X[tr],y[tr])
            dp=mdl.predict_proba(X[dev])[:,1];hp=mdl.predict_proba(X[held])[:,1]
            old=prior_diagnostics[(prior_diagnostics.history==history)&(prior_diagnostics.model==model)]
            if len(old)!=1:raise ValueError('Missing Stage3 original diagnostics')
            dv=scored(y[dev],dp);hv=scored(y[held],hp)
            if max(abs(dv['auroc']-float(old.iloc[0].development_auroc)),abs(dv['average_precision']-float(old.iloc[0].development_ap)))>1e-10:
                raise ValueError('The corrected model diagnostic did not reproduce Stage3 original')
            if bool(old.iloc[0].development_labels_in_training)!=(history=='expanded'):
                raise ValueError('Incorrect overlap flag from Stage3')
            diagnostics.append(dict(training_history=history,model=model,n_training=len(tr),
                june3_metric_independent=(history=='short'),june3_diagnostic_scope=('independent_development' if history=='short' else 'IN_SAMPLE_NOT_VALIDATION'),
                june3_auc=dv['auroc'],june3_ap=dv['average_precision'],june3_brier=dv['brier'],
                june4_diagnostic_scope='first_day_of_ORIGINAL_evaluation_holdout_NOT_for_model_selection',
                june4_n=len(held),june4_true_positives=int(y[held].sum()),june4_auc=hv['auroc'],june4_ap=hv['average_precision'],
                june4_brier=hv['brier'],june4_recall_at_top10pct=hv['recall_at_top10pct']))
    pth=stage3_dir/'Stage3_Policy_Day_Performance.csv.gz'
    perf=pd.read_csv(pth)
    row_count=check_policy_key(perf)
    comparisons=pd.read_csv(stage3_dir/'Stage3_Matched_Comparisons.csv')
    effects,nmatched=rederive_effects(perf,comparisons)


    hp=effects[effects.comparison=='H2_adaptive_audit_minus_priority'].pivot(index='model',columns='history',values='mean_difference')
    interactions=hp.assign(short_minus_expanded=hp['short']-hp['expanded']).reset_index()

    org=df.org_key.astype(str).to_numpy()
    refseen=set(org[short]);bigseen=set(org[expanded]); rows=[]
    for day in pd.date_range(EVAL_START,'2024-06-16').strftime('%Y-%m-%d'):
        idx=np.flatnonzero(days==day); counts=pd.Series(org[idx]).value_counts()
        rows.append(dict(day=day,n_incidents=len(idx),n_true_positive=int(y[idx].sum()),true_positive_fraction=float(y[idx].mean()),
            n_organizations=len(counts),top_organization_fraction=float(counts.iloc[0]/len(idx)),
            hhi_organization_concentration=float(((counts/len(idx))**2).sum()),
            original_warmup_organization_coverage=float(np.isin(org[idx],list(refseen)).mean()),
            expanded_history_organization_coverage=float(np.isin(org[idx],list(bigseen)).mean())))
    pd.DataFrame(diagnostics).to_csv(out/'Corrected_Classifier_Diagnostics.csv',index=False)
    effects.to_csv(out/'Independently_Recalculated_Stage3_Effects.csv',index=False)
    interactions.to_csv(out/'Matched_History_Effect_Interactions.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'Daily_Organization_And_Prevalence.csv',index=False)
    pd.DataFrame(gate_external_report()).to_csv(out/'External_Dataset_Eligibility.csv',index=False)
    report={'status':'PASS_INTERNAL_AUDIT_NOT_EXTERNAL_VALIDATION','genuine_incidents':len(df),'verified_sample_sha256':digest,
        'stage3_policy_day_rows_checked':row_count,'stage3_contrasts_reproduced':nmatched,'stage3_hashed_artifacts_verified':manifest_count,'corrected_classifier_rows':len(diagnostics),
        'initial_development_comparisons_invalid_due_to_training_overlap':sum(history=='expanded' for history in ['expanded'])*len(MODELS),
        'first_day_holdout':'2024-06-04','not_confirmatory':True,
        'external_validation_status':'NO_EQUIVALENT_ANALYST_ADJUDICATED_DATASET_VERIFIED',
        'caution':'June4 scores are valid heldout descriptions, but June4 belongs to the existing analysis and cannot be reused to select models.',
        'message':'Internally reproducible exploratory findings. No external dataset validation, field causal inference, or prospective confirmation.'}
    (out/'Final_Validation_Gate.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    with (out/'Artifact_SHA256_Manifest.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['file','sha256','bytes'])
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!='Artifact_SHA256_Manifest.csv':w.writerow([p.name,filehash(p),p.stat().st_size])
    return report
