"""Phase 3 development-only policy replay. Frozen Phase 1 code is reused unchanged.

The evaluator can score development truth, while policy receives labels solely
from the frozen Phase 1 review-day + 2 cohort-release mechanism.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .phase0 import EVAL_DAYS
from .phase1 import SEEDS, DELAY, select_day, estimate, analytic_interval, released_cohorts
from .replay import feature_matrix, select_review
from .stage3 import model_factory
from .common import sha

HISTORIES=(('short','2024-06-03'),('expanded','2024-06-04'))
FEATURES=['DetectorId','AlertTitle','Category','EntityType','EvidenceRole']


def definitions():
    fixed=[dict(id=f'fixed_{int(s*100):03d}',family='fixed',share=s,diagnostic=False)
           for s in (0.,.10,.20,.40,1.)]
    decay=[dict(id=f'decay_{shape}_a{int(a*100):02d}_T{T:02d}',family='decay',a0=a,T=T,
                shape=shape,diagnostic=False)
           for shape in ('linear','exponential') for a in (.20,.30,.40,.50) for T in (2,4,6,9,13,20)]
    adaptive=[dict(id=f'adaptive_{signal}_tau{int(tau*100):02d}_k{str(k).replace(".","p")}',
                   family='adaptive',signal=signal,tau=tau,kappa=k,diagnostic=False)
              for signal in ('E2','EWMA','LCB') for tau in (.15,.25,.35,.45) for k in (.5,1.,2.,4.)]
    oracle=[dict(id='oracle_O1',family='oracle',signal='O1',diagnostic=True,
                 selected_adaptive_parameters=True),
            dict(id='oracle_O2',family='oracle',signal='O2',diagnostic=True,
                 selected_adaptive_parameters=True)]
    return fixed+decay+adaptive+oracle


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def seal(obj):
    return dict(obj,configuration_sha256=hashlib.sha256(canonical(obj)).hexdigest())


def verify_config(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    claimed=data.get('configuration_sha256')
    bare={k:v for k,v in data.items() if k!='configuration_sha256'}
    if claimed!=hashlib.sha256(canonical(bare)).hexdigest():
        raise ValueError('STOP: Phase 3 config hash mismatch')
    expected=dict(phase='3',scope='development_only',model='SGD_original',
       histories=[dict(name=h,cutoff_exclusive=d) for h,d in HISTORIES],
       seeds=list(SEEDS),days=list(EVAL_DAYS),budget=.08,delay=2,top_fraction=.10,
       n_hash_features=32768,features=FEATURES,
       undefined_signal='hold',ewma_beta=.5,share_min=.10,share_max=.50,
       daily_change_cap=.10,first_two_adaptive_shares=[.5,.5],
       objective='mean_2_histories_10_seeds_equal_day_normalized_recall_at_10pct',
       selection_tolerance=1e-12,
       definitions=definitions())
    if bare!=expected:
        raise ValueError('STOP: Phase 3 enumeration or specification mismatch')
    if sum(d['family']=='fixed' for d in data['definitions'])!=5 or sum(d['family']=='decay' for d in data['definitions'])!=48 or sum(d['family']=='adaptive' for d in data['definitions'])!=48 or sum(d['family']=='oracle' for d in data['definitions'])!=2:
        raise ValueError('STOP: Phase 3 policy-count mismatch')
    return data


def decay_share(a0,T,shape,t):
    factor=max(0.,1-t/T) if shape=='linear' else math.exp(-t/T)
    return .10+(a0-.10)*factor


class Controller:
    """State depends solely on released cohort data; diagnostics O2 deliberately oracle."""
    def __init__(self,definition):
        self.d=definition;self.previous=None;self.ewma=None
        self.held=[];self.last_signal=np.nan

    def step(self,t,cohorts,true_cohorts=None):
        d=self.d;family=d['family'];signal=np.nan;defined=False;source_index=None
        if family=='fixed':
            s=float(d['share'])
        elif family=='decay':
            s=decay_share(d['a0'],d['T'],d['shape'],t)
        else:
            if t<=1:
                s=.50
            else:
                if d['signal'] in ('O1','O2'):
                    assert true_cohorts is not None
                    day=t-2 if d['signal']=='O1' else t
                    target=next((v['recall'] for k,v in true_cohorts if k==day),np.nan)
                    signal=float(target);source_index=day
                else:
                    eligible=[(k,f) for k,f in cohorts if k+DELAY<=t]
                    assert all(k+DELAY<=t for k,_ in eligible)
                    if eligible:
                        k,frame=eligible[-1]
                        source_index=k
                        e=estimate([frame],method='E2')
                        if np.isfinite(e):
                            if d['signal']=='E2': signal=float(e)
                            elif d['signal']=='EWMA':
                                self.ewma=float(e) if self.ewma is None else .5*float(e)+.5*self.ewma
                                signal=self.ewma
                            elif d['signal']=='LCB': signal=float(analytic_interval([frame],method='E2')[0])
                            else:raise ValueError('Unknown signal')

                defined=bool(np.isfinite(signal))
                if not defined:
                    self.held.append(t)
                    s=self.previous
                else:
                    target=float(np.clip(.10+d['kappa']*max(0.,d['tau']-signal),.10,.50))
                    s=self.previous+float(np.clip(target-self.previous,-.10,.10))
            if t<=1:defined=False
            if not .10-1e-12<=s<=.50+1e-12:raise AssertionError('Adaptive bounds')
            if self.previous is not None and abs(s-self.previous)>.10+1e-12:
                raise AssertionError('Adaptive change cap')
        self.previous=float(s);self.last_signal=signal
        return float(s),float(signal),bool(defined),source_index


def _special_select(scores,labels,share,rng):
    """Use the exact frozen Phase 1 helper for all ordinary priority_audit shares."""
    if share not in (0.,1.):return select_day(scores,labels,share,rng)
    n=len(scores);k=max(1,math.ceil(.10*n));truth_y=np.asarray(labels)
    ranks=np.empty(n,dtype=int)
    ranks[np.lexsort((np.arange(n),-np.asarray(scores)))]=np.arange(1,n+1)
    b=max(1,math.ceil(.08*n))
    choice='priority' if share==0. else 'random'
    selected,pi,flags,b=select_review(choice,np.asarray(scores),.08,share,rng)
    assert len(selected)==b
    assert int(flags.sum())==(0 if share==0. else b)
    records=[dict(index=int(j),score=float(scores[j]),rank=int(ranks[j]),
       stratum='audit' if int(a) else 'priority',pi=float(p),
       label=int(truth_y[j]),in_top=int(ranks[j]<=k)) for j,p,a in zip(selected,pi,flags)]
    positives=int(truth_y.sum());captured=int(truth_y[ranks<=k].sum())
    recall=captured/positives if positives else np.nan
    truth=dict(recall=float(recall),precision=float(np.mean(truth_y[ranks<=k])),
       normalized=float(recall/min(1,k/positives)) if positives else np.nan,
       positives=positives,k=k,n=n)
    return records,truth


def replay(X,y,day,dev_start,definition,history,seed,require_days=EVAL_DAYS):
    """Shares are the sole new hook in the frozen Phase 1 replay ordering."""
    cutoff=dict(HISTORIES)[history]
    train_ids=np.flatnonzero(np.asarray(day[:dev_start])<cutoff)
    if np.unique(y[train_ids]).size!=2:raise ValueError('STOP: training history lacks both classes')
    base=model_factory('SGD_original');base.fit(X[train_ids],y[train_ids])
    m=deepcopy(base);rng=np.random.default_rng(seed);queue=[];cohorts=[];truth_cohorts=[]
    controller=Controller(definition);output=[];e2rows=[];targets=[];release_violations=0
    for t,d in enumerate(require_days):
        ready=[q for q in queue if q[0]<=t];queue=[q for q in queue if q[0]>t]
        if ready:
            indices=np.array([q[1] for q in ready],int)
            assert all(q[0]<=t for q in ready)
            m.partial_fit(X[indices],y[indices],classes=np.array([0,1]))
        idx=np.flatnonzero(np.asarray(day)==d)
        if not len(idx):raise ValueError('STOP: empty development day '+str(d))
        scores=m.predict_proba(X[idx])[:,1]


        if definition['family']=='oracle' and definition['signal']=='O2':
            k=max(1,math.ceil(.10*len(idx)));rank=np.lexsort((np.arange(len(idx)),-scores))[:k]
            positives=int(y[idx].sum())
            today_recall=float(y[idx][rank].sum()/positives) if positives else np.nan
            just_truth=[*truth_cohorts,(t,dict(recall=today_recall))]
        else:just_truth=truth_cohorts
        share,signal,defined,signal_review_t=controller.step(t,cohorts,just_truth)
        if signal_review_t is not None and definition.get('signal')!='O2':
            if signal_review_t+DELAY>t:release_violations+=1
        rows,truth=_special_select(scores,y[idx],share,rng)
        for r in rows:queue.append((t+DELAY,int(idx[r['index']])))
        cohort=pd.DataFrame(rows);cohorts.append((t,cohort));truth_cohorts.append((t,truth))
        released=released_cohorts(cohorts,t,1)
        point=estimate(released,'E2') if released else np.nan
        low,high=analytic_interval(released,'E2') if released else (np.nan,np.nan)
        n_audit=int((cohort.stratum=='audit').sum())
        n_pos=int(cohort.loc[cohort.stratum=='audit','label'].sum())
        n_rev=int(len(cohort));review_positives=int(cohort.label.sum())
        auc=float(roc_auc_score(y[idx],scores)) if np.unique(y[idx]).size==2 else np.nan
        output.append(dict(config_id=definition['id'],family=definition['family'],diagnostic=bool(definition['diagnostic']),
            history=history,seed=int(seed),day=d,t=t,share=share,n_audit=n_audit,
            n_audit_positives=n_pos,n_reviewed=n_rev,review_positives=review_positives,
            signal=signal,signal_defined=defined,signal_review_t=signal_review_t,
            held_signal=(t in controller.held),E2=point,E2_analytic_low=low,E2_analytic_high=high,
            true_recall_raw=truth['recall'],true_recall_normalized=truth['normalized'],
            AUROC=auc,yield_immediate=review_positives/n_rev,
            n_held_days=len(controller.held)))
        targets.append(dict(history=history,share=share,seed=int(seed),day=d,**truth))
        if released:
            e2rows.append(dict(history=history,share=share,seed=int(seed),day=d,W=1,estimator='E2',
                estimate=point,analytic_low=low,analytic_high=high,
                released_first_day=require_days[t-2],released_last_day=require_days[t-2],
                n_audit=int((released[0].stratum=='audit').sum()),
                n_audit_positives=int(released[0].loc[released[0].stratum=='audit','label'].sum())))
    assert release_violations==0
    for row in output:row['n_held_days']=len(controller.held)
    if len(output)!=len(require_days):raise AssertionError('Incomplete trajectory')
    return output,e2rows,targets,dict(config_id=definition['id'],history=history,seed=seed,
       n_held_days=len(controller.held),held_days=[require_days[t] for t in controller.held],
       release_violations=release_violations)


def read_safe_inputs(incidents,assignments):
    """Evaluation labels/features are excluded in the parser via skiprows.

    Pass 1 projects only incident_key and ts; pass 2 passes ONLY historical
    and development CSV row indices into a parser with feature/label columns.
    """
    meta=pd.read_csv(incidents,usecols=['incident_key','ts'],dtype={'incident_key':'string'})
    meta['day']=pd.to_datetime(meta.ts,utc=True).dt.strftime('%Y-%m-%d')
    assignment=pd.read_csv(assignments,dtype={'incident_key':'string'})
    if 'bucket' in assignment:
        devkeys=set(assignment.loc[assignment.bucket.astype(str)=='0','incident_key'].astype(str))
    elif 'group' in assignment:
        devkeys=set(assignment.loc[assignment.group=='dev','incident_key'].astype(str))
    else:raise ValueError('STOP: assignment group/bucket missing')
    if assignment.incident_key.duplicated().any() or meta.incident_key.duplicated().any():
        raise ValueError('STOP: duplicate incident keys')
    historical=meta.day<'2024-06-04'
    development=meta.day.isin(EVAL_DAYS)&meta.incident_key.astype(str).isin(devkeys)
    chosen=historical|development
    row_numbers=set((np.flatnonzero(chosen.to_numpy())+1).tolist())
    selected=pd.read_csv(incidents,usecols=['incident_key','ts','y','org_key']+FEATURES,
       dtype={f:'string' for f in FEATURES},skiprows=lambda i:i>0 and i not in row_numbers)
    if len(selected)!=int(chosen.sum()):raise ValueError('STOP: unexpected safe projection size')
    selected['day']=pd.to_datetime(selected.ts,utc=True).dt.strftime('%Y-%m-%d')
    selected['y']=selected.y.astype(int)
    selected['incident_key']=selected.incident_key.astype(str)

    history=selected[selected.day<'2024-06-04'].copy()
    dev=selected[selected.day.isin(EVAL_DAYS)&selected.incident_key.isin(devkeys)].copy()
    if dev.empty or set(dev.day)!=set(EVAL_DAYS):raise ValueError('STOP: missing dev days')
    return pd.concat([history,dev],ignore_index=True),len(history)


def select_best(summary,family):
    g=summary.loc[summary.family==family].copy()
    if g.empty or not np.isfinite(g.J).all():raise ValueError('STOP: invalid objective')
    max_j=float(g.J.max())
    near=g.loc[(max_j-g.J).abs()<1e-12].copy()
    if near.empty:near=g.loc[g.J==max_j]
    near=near.sort_values(['mean_share','config_id'],kind='stable')
    return near.iloc[0].to_dict()


def grid_edge(definition):
    if definition['family']=='fixed':return definition['share'] in (0.,1.)
    if definition['family']=='decay':return definition['a0'] in (.20,.50) or definition['T'] in (2,20)
    if definition['family']=='adaptive':return definition['tau'] in (.15,.45) or definition['kappa'] in (.5,4.)
    return False


def _write_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _finite_or_none(x):
    return x if not isinstance(x,(float,np.floating)) or np.isfinite(x) else None


def run(incidents,assignments,output,feature_config,frozen,synthetic=False,limit_configs=None):
    start=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    fc=json.loads(Path(feature_config).read_text(encoding='utf-8'))
    if fc['available_feature_columns']!=FEATURES or int(fc['n_hash_features'])!=frozen['n_hash_features']:
        raise ValueError('STOP: Phase 1 feature configuration mismatch')
    checkpoint_inputs=dict(incidents_sha256=sha(incidents),assignments_sha256=sha(assignments),
         feature_config_sha256=sha(feature_config))
    data,dev_start=read_safe_inputs(incidents,assignments)
    if not synthetic and dev_start!=74958:raise ValueError('STOP: history length differs from accepted Phase 1 full history')
    X=feature_matrix(data,FEATURES,frozen['n_hash_features']);y=data.y.to_numpy(int);day=data.day.to_numpy(str)
    defs=[d for d in frozen['definitions'] if d['family']!='oracle']
    if limit_configs is not None:
        if not synthetic:raise ValueError('STOP: configuration limits allowed only in synthetic test')
        defs=defs[:limit_configs]
    arms_dir=out/'checkpoints';arms_dir.mkdir(exist_ok=True)
    rows=[];holds=[];reused=0;runtime_one=None
    for d in defs:
        path=arms_dir/(d['id']+'.json')
        if path.exists():
            checkpoint=json.loads(path.read_text(encoding='utf-8'))
            if (checkpoint.get('config_hash')!=frozen['configuration_sha256'] or
                checkpoint.get('definition')!=d or checkpoint.get('inputs')!=checkpoint_inputs):
                raise ValueError('STOP: checkpoint config mismatch')
            result=checkpoint['rows'];arm_holds=checkpoint['holds'];reused+=1
        else:
            result=[];arm_holds=[];begin=time.perf_counter()
            for hist,_ in HISTORIES:
                for seed in SEEDS:
                    rr,_,_,hh=replay(X,y,day,dev_start,d,hist,seed)
                    result.extend(rr);arm_holds.append(hh)
            if runtime_one is None:runtime_one=(time.perf_counter()-begin)/20
            _write_json(path,dict(config_hash=frozen['configuration_sha256'],definition=d,inputs=checkpoint_inputs,
                rows=[{k:_finite_or_none(v) for k,v in r.items()} for r in result],holds=arm_holds))
        rows.extend(result);holds.extend(arm_holds)
    frame=pd.DataFrame(rows)
    expected=len(defs)*2*10*13
    if len(frame)!=expected:raise AssertionError('STOP: incomplete configurations')
    if frame[['config_id','history','seed','day']].duplicated().any():raise AssertionError('STOP: duplicate run')
    def _summary(df):
        pair=df.groupby(['history','seed'],sort=False)['true_recall_normalized'].mean()
        if pair.isna().any():raise ValueError('STOP: undefined J; no unregistered substitution')
        history_j=pair.groupby(level=0).mean()
        seed_mean=pair.groupby(level=1).mean()
        return dict(J=float(pair.mean()),J_short=float(history_j['short']),
           J_expanded=float(history_j['expanded']),
           seed_SE=float(seed_mean.std(ddof=1)/np.sqrt(len(seed_mean))),
           mean_share=float(df.share.mean()),mean_yield=float(df.yield_immediate.mean()))
    summaries=[]
    for d in defs:
        vals=_summary(frame[frame.config_id==d['id']])
        summaries.append(dict(config_id=d['id'],family=d['family'],diagnostic=False,**vals))
    summ=pd.DataFrame(summaries)
    selected={}
    if limit_configs is None:
        for family in ('fixed','decay','adaptive'):
            row=select_best(summ,family)
            spec=next(d for d in defs if d['id']==row['config_id'])
            selected[family]=dict(config_id=spec['id'],J=row['J'],mean_share=row['mean_share'],
                                  grid_edge=grid_edge(spec))
        adaptive_spec=next(d for d in defs if d['id']==selected['adaptive']['config_id'])
        for o in (d for d in frozen['definitions'] if d['family']=='oracle'):
            actual=dict(o,tau=adaptive_spec['tau'],kappa=adaptive_spec['kappa'])
            path=arms_dir/(o['id']+'.json')
            if path.exists():
                chk=json.loads(path.read_text(encoding='utf-8'))
                if (chk.get('config_hash')!=frozen['configuration_sha256'] or
                    chk.get('definition')!=actual or chk.get('inputs')!=checkpoint_inputs):
                    raise ValueError('STOP: oracle checkpoint mismatch')
                rr=chk['rows'];hh=chk['holds'];reused+=1
            else:
                rr=[];hh=[]
                for hist,_ in HISTORIES:
                    for seed in SEEDS:
                        r,_,_,h=replay(X,y,day,dev_start,actual,hist,seed)
                        rr.extend(r);hh.append(h)
                _write_json(path,dict(config_hash=frozen['configuration_sha256'],definition=actual,inputs=checkpoint_inputs,
                    rows=[{k:_finite_or_none(v) for k,v in r.items()} for r in rr],holds=hh))
            rows.extend(rr);holds.extend(hh)
            vals=_summary(pd.DataFrame(rr));summaries.append(dict(config_id=o['id'],family='oracle',diagnostic=True,**vals))
    full=pd.DataFrame(rows);quality=pd.DataFrame(summaries)
    full.to_csv(out/'dev_policy_daily.csv',index=False,float_format='%.17g')
    quality.to_csv(out/'config_summary.csv',index=False,float_format='%.17g')
    if limit_configs is None:
        payload=dict(phase3_configuration_sha256=frozen['configuration_sha256'],
          selections=selected,tie_tolerance=1e-12)
        digest=hashlib.sha256(canonical(payload)).hexdigest()
        _write_json(out/'selected_policies.json',dict(payload,selection_sha256=digest))
    integrity=dict(status='PASS',synthetic=synthetic,config_sha256=frozen['configuration_sha256'],
         expected_configurations=len(defs)+(2 if limit_configs is None else 0),
         observed_configurations=int(full.config_id.nunique()),
         expected_daily_rows=(len(defs)+(2 if limit_configs is None else 0))*260,
         observed_daily_rows=len(full),release_violations=sum(h['release_violations'] for h in holds),
         total_held_signals=sum(h['n_held_days'] for h in holds),held_by_arm_history_seed=holds,
)
    if integrity['observed_daily_rows']!=integrity['expected_daily_rows'] or integrity['release_violations']:
        integrity['status']='FAIL'
        raise AssertionError('STOP: integrity failure')
    _write_json(out/'integrity.json',integrity)
    elapsed=time.perf_counter()-start
    _write_json(out/'runtime_diagnostics.json',dict(elapsed_seconds=elapsed,checkpoint_arms_reused=reused,
        measured_one_synthetic_replay_seconds=runtime_one,
        synthetic_equivalent_2060_replays_seconds=(runtime_one*103*20 if runtime_one is not None else None)))
    held=sum(h['n_held_days'] for h in holds)
    report=['# Phase 3 development-only policy tuning',
      f'Phase 3 config SHA-256: `{frozen["configuration_sha256"]}`',
      f'Configurations completed: {integrity["observed_configurations"]}; rows: {len(full)}',
      f'Label-release violations: {integrity["release_violations"]}',
      f'D1 held signals (all arm/history/seed trajectories): {held}',
      'D1 hold counts and held dates by trajectory: see integrity.json',
      'Oracle O1/O2 arms: diagnostic only; excluded from selection.',
      'Phase 3 has no performance gate; no evaluation-stream labels or features are loaded.',
      'Measured runtime and checkpoint-resume counts are in runtime_diagnostics.json.',
      'GUIDE runtime is unverified: 2,060 full trajectories; synthetic replay speed is not representative of GUIDE.',
    ]
    if selected:
        report += [f'Selected {k}: {v["config_id"]}; J={v["J"]:.12g}; grid edge={v["grid_edge"]}'
                   for k,v in selected.items()]
    (out/'PHASE3_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    artifacts=['dev_policy_daily.csv','config_summary.csv','integrity.json','PHASE3_REPORT.md']
    if selected:artifacts+=['selected_policies.json']
    _write_json(out/'output_hashes.json',dict(sha256={p:sha(out/p) for p in artifacts}))
    return dict(integrity,checkpoint_arms_reused=reused)
