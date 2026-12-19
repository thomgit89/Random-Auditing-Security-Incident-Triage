"""Phase 4 preregistered replay. No evaluation access without external authorization.

Frozen Phase 0--3 implementations are imported, never modified. The policy
controller never receives stream identity, absolute dates, or future labels.
"""
from __future__ import annotations
import hashlib, json, math, time
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .phase0 import EVAL_DAYS
from .phase1 import SEEDS, DELAY, estimate, analytic_interval, released_cohorts
from .phase3 import (FEATURES,HISTORIES,definitions,Controller,_special_select,
                     canonical,seal,_write_json,_finite_or_none)
from .replay import feature_matrix,select_review
from .stage3 import model_factory
from .common import sha

LOCK='a42365dae73b80281a0d734dad40cd1a4099bd85f11b4674e058d4150f3b0b0b'
PHASE3='49adbee4a07853a30313e13cea083863e2014abf30c22299c1ca377eac9e82d3'
SELECTION='66d52f9ce2929df31873805b72b381d182191b267bf3435ead1d19396e7078ac'
PHASE1='15a34f5925c28531624d384a5c370fd9ab460b2197de1570d8fb8d7bb1d4a541'
PHASE0='3d6c286e1353236b3457a011a20cb9a8cec26a589ab685dab31dad261d47b8c3'
CLASSIFIERS=('SGD_original','SGD_regularized','MultinomialNB')
FIXED=('fixed_000','fixed_010','fixed_020','fixed_040','fixed_100')
MATCHED=('fixed-priority','frozen-priority','fixed-audit','frozen-audit','frozen-random')
ARMS=(*FIXED,'decay_linear_a50_T06','adaptive_EWMA_tau35_k2p0','oracle_O1','oracle_O2',*MATCHED)


def verify_sealed(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    content={k:v for k,v in data.items() if k!='configuration_sha256'}
    if data.get('configuration_sha256')!=hashlib.sha256(canonical(content)).hexdigest():
        raise ValueError('STOP: Phase 4 configuration hash mismatch')
    return data


def verify_frozen(config,prereg,phase1,phase3,selection,feature_config):
    """All verification must occur before *any* incident file is opened."""
    c=verify_sealed(config)
    if sha(prereg)!=LOCK or c['preregistration_sha256']!=LOCK:
        raise ValueError('STOP: locked preregistration hash mismatch')
    one=json.loads(Path(phase1).read_text(encoding='utf-8'))
    if one.get('configuration_sha256')!=PHASE1:
        raise ValueError('STOP: frozen Phase 1 configuration mismatch')
    onebare={k:v for k,v in one.items() if k!='configuration_sha256'}
    if hashlib.sha256(canonical(onebare)).hexdigest()!=PHASE1:
        raise ValueError('STOP: Phase 1 canonical hash invalid')
    from .phase3 import verify_config as verify_phase3
    three=verify_phase3(phase3)
    selected=json.loads(Path(selection).read_text(encoding='utf-8'))
    sbare={k:v for k,v in selected.items() if k!='selection_sha256'}
    if selected.get('selection_sha256')!=hashlib.sha256(canonical(sbare)).hexdigest():
        raise ValueError('STOP: Phase 3 selection self-hash invalid')
    if three['configuration_sha256']!=PHASE3 or selected['selection_sha256']!=SELECTION or selected['phase3_configuration_sha256']!=PHASE3:
        raise ValueError('STOP: Phase 3 hash mismatch')
    f=json.loads(Path(feature_config).read_text(encoding='utf-8'))
    if f['source_integrity_expectations']['dataset_sha256']!=PHASE0:
        raise ValueError('STOP: Phase 0 approved source hash mismatch')
    if f['available_feature_columns']!=FEATURES or f['n_hash_features']!=32768:
        raise ValueError('STOP: immutable Phase 1 feature configuration mismatch')
    expect={'preregistration_sha256':LOCK,'phase1_configuration_sha256':PHASE1,
      'phase0_source_sha256':PHASE0,'phase3_configuration_sha256':PHASE3,
      'phase3_selection_sha256':SELECTION,'phase1_frozen_file_sha256':sha(phase1),
      'selected_policy_ids':{k:selected['selections'][k]['config_id'] for k in ('fixed','decay','adaptive')},
      'classifiers':list(CLASSIFIERS),'stream_buckets':['0','1','2','3','4'],
      'histories':[h for h,_ in HISTORIES],'seeds':list(SEEDS),'days':list(EVAL_DAYS),
      'policy_arms':list(ARMS[:9]),'matched_arms':list(MATCHED),
      'budget':.08,'delay':2,'top_fraction':.10,'audit_fraction_matched':.20,
      'undefined_signal':'hold','primary_undefined':'stop','C5_tolerance':1e-12,
      'NI_margin':.010,'drift_threshold':-.03,'bootstrap_block':3,'bootstrap_B':2000,
      'bootstrap_seed':20261116}
    actual={k:v for k,v in c.items() if k!='configuration_sha256'}
    if actual!=expect:raise ValueError('STOP: Phase 4 frozen enumeration/spec mismatch')
    legal={d['id'] for d in definitions()}
    if not set(c['selected_policy_ids'].values())<=legal or c['selected_policy_ids']['fixed']!='fixed_100':
        raise ValueError('STOP: selections invalid')
    if len(set(ARMS))!=14:raise ValueError('STOP: duplicate execution arms')
    return c,three,selected


def authorize(mode,token,config):
    if mode not in ('dev','evaluation'):raise ValueError('STOP: invalid mode')
    if mode=='evaluation' and token!=config['preregistration_sha256']:
        raise PermissionError('STOP: evaluation authorization missing or incorrect')
    if mode=='dev' and token is not None:
        raise PermissionError('STOP: evaluation token not accepted in dev mode')


def read_partition(incidents,assignments,mode):
    """Project incident_key/timestamp first. Sensitive columns are parsed only for selected rows.

    pandas skiprows is record-aware for quoted CSV newlines. No eval label or
    feature field is parsed while in development mode.
    """
    meta=pd.read_csv(incidents,usecols=['incident_key','ts'],dtype={'incident_key':'string'})
    meta['day']=pd.to_datetime(meta.ts,utc=True).dt.strftime('%Y-%m-%d')
    groups=pd.read_csv(assignments,dtype={'incident_key':'string'})
    if meta.incident_key.duplicated().any() or groups.incident_key.duplicated().any():
        raise ValueError('STOP: duplicate incident keys')
    if 'bucket' not in groups:raise ValueError('STOP: bucket missing')
    groupmap=groups.set_index('incident_key')['bucket'].astype(str)
    b=meta.incident_key.map(groupmap)
    if b.isna().any():raise ValueError('STOP: missing organization assignments')
    historical=(meta.day<'2024-06-04')
    desired=['0'] if mode=='dev' else ['1','2','3','4','5']
    in_days=meta.day.isin(EVAL_DAYS)
    selected=historical|(in_days&b.isin(desired))
    rowset=set(np.flatnonzero(selected.to_numpy())+1)
    chosen=pd.read_csv(incidents,usecols=['incident_key','ts','y']+FEATURES,
         dtype={k:'string' for k in FEATURES},skiprows=lambda i:i>0 and i not in rowset)
    if len(chosen)!=int(selected.sum()):raise ValueError('STOP: row projection mismatch')
    chosen['day']=pd.to_datetime(chosen.ts,utc=True).dt.strftime('%Y-%m-%d')
    chosen['y']=chosen.y.astype(int)
    hist=chosen[chosen.day<'2024-06-04'].copy()
    hist['stream']='history'
    parts=[hist]
    for bucket in desired:
        label='dev' if mode=='dev' else str(int(bucket)-1)
        keys=set(meta.loc[in_days&(b==bucket),'incident_key'].astype(str))
        q=chosen[chosen.day.isin(EVAL_DAYS)&chosen.incident_key.astype(str).isin(keys)].copy()
        if set(q.day)!=set(EVAL_DAYS):raise ValueError('STOP: incomplete stream '+label)
        q['stream']=label
        parts.append(q)
    joined=pd.concat(parts,ignore_index=True)
    return joined,len(hist), ['dev'] if mode=='dev' else ['0','1','2','3','4']


def _truth(y,scores):
    n=len(y);k=max(1,math.ceil(.10*n));ranking=np.lexsort((np.arange(n),-scores))
    positives=int(y.sum());picked=int(y[ranking[:k]].sum())
    raw=picked/positives if positives else np.nan
    norm=raw/min(1,k/positives) if positives else np.nan
    auc=float(roc_auc_score(y,scores)) if len(np.unique(y))==2 else np.nan
    ap=float(average_precision_score(y,scores)) if positives else np.nan
    return dict(positives=positives,n=n,k=k,recall=raw,normalized=norm,
       AUROC=auc,AP=ap,precision_at_k=picked/k,population_TPR=float(np.sum((scores>=.5)&(y==1))/positives) if positives else np.nan)


def _selected_rows(scores,y,share,rng,selection=None):
    if selection is None:
        records,truth=_special_select(scores,y,share,rng)
        ids=np.asarray([r['index'] for r in records],int)
        return records,ids
    ids,prop,flags,b=select_review(selection,np.asarray(scores),.08,share,rng)
    n=len(scores);rank=np.empty(n,int);rank[np.lexsort((np.arange(n),-scores))]=np.arange(1,n+1)
    k=max(1,math.ceil(.1*n))
    rows=[dict(index=int(i),score=float(scores[i]),rank=int(rank[i]),
          stratum='audit' if int(a) else 'priority',pi=float(p),label=int(y[i]),
          in_top=int(rank[i]<=k)) for i,p,a in zip(ids,prop,flags)]
    return rows,np.asarray(ids,int)


def replay(X,y,days,start,indices,definition,history,seed,classifier,stream):
    """A stream name is output metadata ONLY; it is not sent to Controller.

    Identical SGD_original controller/replay ordering to frozen Phase 3; matched
    controls use a frozen f0 selector, and frozen learners never update.
    """
    train=np.flatnonzero(np.asarray(days[:start])<dict(HISTORIES)[history])
    if len(np.unique(y[train]))!=2:raise ValueError('STOP: nonbinary history')
    f0=model_factory(classifier);f0.fit(X[train],y[train]);m=deepcopy(f0)
    rng=np.random.default_rng(seed);queue=[];cohorts=[];truth_cohorts=[]
    matched=definition['family']=='matched';frozen=matched and definition['frozen']
    controller=None if matched else Controller(definition)
    records=[];release_violations=0;review_signatures=[]
    idx_days=[np.asarray(indices[d],int) for d in EVAL_DAYS]
    for t,idx in enumerate(idx_days):
        ready=[q for q in queue if q[0]<=t];queue=[q for q in queue if q[0]>t]
        if ready and not frozen:
            assert all(q[0]<=t for q in ready)
            ii=np.asarray([q[1] for q in ready],int)
            m.partial_fit(X[ii],y[ii],classes=np.array([0,1]))
        scores=m.predict_proba(X[idx])[:,1]
        selector_scores=f0.predict_proba(X[idx])[:,1] if matched else scores
        if not matched:
            truth_for_controller=truth_cohorts if definition['family']=='oracle' else None
            if definition['family']=='oracle' and definition['signal']=='O2':
                truth_for_controller=[*truth_cohorts,(t,dict(recall=_truth(y[idx],scores)['recall']))]
            share,signal,defined,src=controller.step(t,cohorts,truth_for_controller)
            if src is not None and definition.get('signal')!='O2' and src+DELAY>t:
                release_violations+=1
            rows,selected=_selected_rows(selector_scores,y[idx],share,rng)
        else:
            share=.20 if definition['selection']=='priority_audit' else (1. if definition['selection']=='random' else 0.)
            signal=np.nan;defined=False;src=None
            rows,selected=_selected_rows(selector_scores,y[idx],share,rng,definition['selection'])
        if len(np.unique(selected))!=len(selected):raise AssertionError('STOP: duplicate reviews')
        review_signatures.append(hashlib.sha256(np.sort(selected).tobytes()).hexdigest())
        for row in rows:queue.append((t+DELAY,int(idx[row['index']])))
        cohort=pd.DataFrame(rows);cohorts.append((t,cohort))
        truth=_truth(y[idx],scores);truth_cohorts.append((t,dict(recall=truth['recall'])))
        if not np.isfinite(truth['normalized']) or not np.isfinite(truth['AUROC']):
            raise ValueError('STOP: undefined primary metric')
        released=released_cohorts(cohorts,t,1)
        e2=estimate(released,'E2') if released else np.nan
        e0=estimate(released,'E0') if released else np.nan
        low,high=analytic_interval(released,'E2') if released else (np.nan,np.nan)
        n_audit=int((cohort.stratum=='audit').sum())
        n_audit_positives=int(cohort.loc[cohort.stratum=='audit','label'].sum())
        n_reviewed=len(cohort);n_reviewed_positives=int(cohort.label.sum())
        yp=y[idx][selected];sp=scores[selected]
        reviewed_tpr=float(np.sum((yp==1)&(sp>=.5))/np.sum(yp==1)) if np.any(yp==1) else np.nan

        last_t=t-DELAY
        tlast=truth_cohorts[last_t][1]['recall'] if last_t>=0 else np.nan
        records.append(dict(config_id=definition['id'],family=definition['family'],diagnostic=bool(definition.get('diagnostic',False)),
          stream=stream,classifier=classifier,history=history,seed=int(seed),day=EVAL_DAYS[t],t=t,
          share=float(share),n_audit=n_audit,n_audit_positives=n_audit_positives,
          n_reviewed=n_reviewed,review_positives=n_reviewed_positives,
          signal=signal,signal_defined=bool(defined),signal_review_t=src,
          held_signal=bool(controller is not None and t in controller.held),
          E2=e2,E2_analytic_low=low,E2_analytic_high=high,E0=e0,T_last=tlast,
          true_recall_raw=truth['recall'],true_recall_normalized=truth['normalized'],
          AUROC=truth['AUROC'],AP=truth['AP'],precision_at_k=truth['precision_at_k'],
          yield_immediate=n_reviewed_positives/n_reviewed,
          population_TPR=truth['population_TPR'],reviewed_TPR=reviewed_tpr,
          positives=truth['positives'],n=truth['n'],n_held_days=(len(controller.held) if controller else 0)))
    for r in records:r['n_held_days']=len(controller.held) if controller else 0
    return records,dict(review_signatures=review_signatures,held_days=list(controller.held) if controller else [],
      release_violations=release_violations,model_frozen=frozen)


def plan_definitions(config,selected):
    candidates={d['id']:d for d in definitions()}
    needed=[*FIXED,selected['selections']['decay']['config_id'],selected['selections']['adaptive']['config_id']]
    if len(set(needed))!=7:raise ValueError('STOP: duplicate selectable policy')
    adaptation=candidates[selected['selections']['adaptive']['config_id']]
    out=[candidates[k] for k in needed]
    for oracle in ('oracle_O1','oracle_O2'):
        out.append(dict(candidates[oracle],tau=adaptation['tau'],kappa=adaptation['kappa']))
    out.extend([dict(id='fixed-priority',family='matched',selection='priority',frozen=False),
       dict(id='frozen-priority',family='matched',selection='priority',frozen=True),
       dict(id='fixed-audit',family='matched',selection='priority_audit',frozen=False),
       dict(id='frozen-audit',family='matched',selection='priority_audit',frozen=True),
       dict(id='frozen-random',family='matched',selection='random',frozen=True)])
    if [x['id'] for x in out]!=list(ARMS):raise ValueError('STOP: Phase 4 unexpected arms')
    return out


def validate_invariants(df,signatures):
    errors=[]
    def fail(test,detail):
        if not test:errors.append(detail)
    key=['stream','classifier','history','seed','day']
    for a,b in [('fixed-priority','frozen-priority'),('fixed-audit','frozen-audit'),('fixed_100','frozen-random')]:
        aa=signatures[a];bb=signatures[b]
        for k in aa:
            fail(k in bb and aa[k]==bb[k],f'matched selected indices {a}/{b}: {k}')
    left=df[df.config_id=='frozen-audit'].set_index(key)
    right=df[df.config_id=='frozen-priority'].set_index(key)
    for metric in ('true_recall_normalized','true_recall_raw','AUROC','AP','precision_at_k'):
        delta=(left[metric]-right[metric]).abs()
        fail(delta.notna().all() and (delta<=1e-12).all(),f'C5 {metric}')
    selectable=df[(df.family!='matched')&(~df.diagnostic)]
    fail((selectable.signal_review_t.isna() | (selectable.signal_review_t+2<=selectable.t)).all(),
         'unreleased signal label')
    adaptive=df[(df.family=='adaptive')]
    fail(adaptive.share.between(.10-1e-12,.50+1e-12).all(),'adaptive share bounds')
    for _,g in adaptive.groupby(['config_id','stream','classifier','history','seed'],sort=False):
        fail((g.sort_values('t').share.diff().dropna().abs()<=.10+1e-12).all(),'adaptive cap')
    fail((df[df.config_id=='fixed_000'].n_audit==0).all(),'fixed_000 audits')
    fail((df[df.config_id=='fixed_100'].n_audit==df[df.config_id=='fixed_100'].n_reviewed).all(),'fixed_100 audits')
    fail(df[['config_id','stream','classifier','history','seed','t']].duplicated().sum()==0,'duplicate rows')
    if not np.isfinite(df[['true_recall_normalized','AUROC']].to_numpy(float)).all():errors.append('undefined primary')
    if errors:raise AssertionError('STOP: integrity failed: '+'; '.join(errors[:8]))
    return dict(status='PASS',release_violations=0,C5_ranking_invariant='PASS',
         matched_review_identity='PASS',adaptive_cap_and_bounds='PASS',
         held_signal_days=int(df.held_signal.sum()),daily_rows=len(df),
         observed_arms=int(df.config_id.nunique()),observed_trajectories=int(df.groupby(['config_id','stream','classifier','history','seed']).ngroups))


def run(incidents,assignments,output,config,prereg,phase1,phase3,selection,feature_config,
        mode='dev',authorize_evaluation=None,synthetic=False,limit_arms=None,limit_classifiers=None):

    frozen,three,selected=verify_frozen(config,prereg,phase1,phase3,selection,feature_config)
    authorize(mode,authorize_evaluation,frozen)
    if synthetic and mode!='dev':raise ValueError('STOP: synthetic mode is development-only')
    defs=plan_definitions(frozen,selected)
    if limit_arms is not None or limit_classifiers is not None:
        if not synthetic:raise ValueError('STOP: partial experiment forbidden')
        if limit_arms is not None:defs=[d for d in defs if d['id'] in limit_arms]
    classifiers=CLASSIFIERS if limit_classifiers is None else tuple(limit_classifiers)
    if mode=='evaluation' and (synthetic or limit_arms is not None or limit_classifiers is not None):
        raise ValueError('STOP: no experimental reductions in evaluation mode')
    input_hashes=dict(incidents_sha256=sha(incidents),assignments_sha256=sha(assignments))
    data,start,streams=read_partition(incidents,assignments,mode)
    if not synthetic and start!=74958:raise ValueError('STOP: history mismatch')
    X=feature_matrix(data,FEATURES,32768);y=data.y.to_numpy(int);days=data.day.to_numpy(str)
    indices={s:{d:np.flatnonzero((data.stream==s)&(data.day==d)) for d in EVAL_DAYS} for s in streams}
    o=Path(output);o.mkdir(parents=True,exist_ok=True);cp=o/'checkpoints';cp.mkdir(exist_ok=True)
    allrows=[];all_signatures={d['id']:{} for d in defs};held=0;reused=0;starttime=time.perf_counter()
    for definition in defs:
      for classifier in classifiers:
       for stream in streams:
        key=f'{definition["id"]}__{classifier}__{stream}'
        file=cp/(key+'.json')
        metadata=dict(config_hash=frozen['configuration_sha256'],input_hashes=input_hashes,
                      definition=definition,classifier=classifier,stream=stream)
        if file.exists():
            record=json.loads(file.read_text(encoding='utf-8'))
            if record.get('metadata')!=metadata:raise ValueError('STOP: checkpoint mismatch')
            rows=record['rows'];trace=record['trace'];reused+=1
        else:
            rows=[];trace={}
            for history,_ in HISTORIES:
                for seed in SEEDS:
                    rr,info=replay(X,y,days,start,indices[stream],definition,history,seed,classifier,stream)
                    rows.extend(rr);trace[f'{history}|{seed}']=info
            _write_json(file,dict(metadata=metadata,rows=[{k:_finite_or_none(v) for k,v in r.items()} for r in rows],trace=trace))
        for name,info in trace.items():
            h,seed=name.split('|')
            for day_index,digest in enumerate(info['review_signatures']):
                all_signatures[definition['id']][(stream,classifier,h,int(seed),day_index)]=digest
            held+=len(info['held_days'])
        allrows.extend(rows)
    df=pd.DataFrame(allrows)
    expected=len(defs)*len(classifiers)*len(streams)*len(HISTORIES)*len(SEEDS)*13
    if len(df)!=expected:raise AssertionError('STOP: incomplete grid')

    if set(d['id'] for d in defs)==set(ARMS) and set(classifiers)==set(CLASSIFIERS):
        integrity=validate_invariants(df,all_signatures)
    else:
        if not synthetic:raise AssertionError('STOP: partial production grid')
        integrity=dict(status='PASS_SYNTHETIC_PARTIAL',observed_arms=len(defs),daily_rows=len(df))
    integrity.update(mode=mode,synthetic=synthetic,config_sha256=frozen['configuration_sha256'],
         expected_daily_rows=expected,held_signal_days=held)
    elapsed=time.perf_counter()-starttime
    df.to_csv(o/'policy_daily.csv',index=False,float_format='%.17g',encoding='utf-8')
    _write_json(o/'integrity.json',integrity)
    _write_json(o/'runtime_diagnostics.json',dict(elapsed_seconds=elapsed,
      checkpoint_groups_reused=reused,nominal_GUIDE_replay_count=14*3*5*2*10))
    (o/'PHASE4_REPORT.md').write_text('# Phase 4 '+mode+' output\n\nIntegrity: '+integrity['status']+'\n'+
      'Evaluation requires separate supervisor authorization.\n',encoding='utf-8')
    names=['policy_daily.csv','integrity.json','PHASE4_REPORT.md']
    _write_json(o/'output_hashes.json',dict(sha256={name:sha(o/name) for name in names}))
    return integrity
