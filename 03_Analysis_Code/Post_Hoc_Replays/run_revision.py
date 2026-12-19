from __future__ import annotations
import os, sys, json, hashlib, time, math, shutil, traceback, subprocess, platform, ctypes, datetime, csv, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
REV=Path(__file__).resolve().parent; ROOT=REV.parents[1]; ORIGINAL=REV.parent/'Main_Evaluation'; OUT=ROOT/'generated'/'post_hoc_replays'
sys.path.insert(0,str(ORIGINAL))
import numpy as np
import pandas as pd
from scipy.stats import t as student, hypergeom
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.feature_extraction import FeatureHasher
from research import phase0, phase3, phase4, phase1
from research.replay import select_review
from research.stage3 import model_factory
import monitoring_fix
import psutil
from copy import deepcopy
AD='adaptive_EWMA_tau35_k2p0'; DE='decay_linear_a50_T06'; FIX=tuple(phase4.FIXED); POLICIES=(*FIX,DE,AD)
METRICS=['true_recall_normalized','true_recall_raw','AUROC','AP','precision_at_k','yield_immediate']
DAYS=list(phase0.EVAL_DAYS); HIST=dict(phase3.HISTORIES); FEATURES=list(phase3.FEATURES)
CFG=json.loads((REV/'settings.json').read_text()); EXPECTED=phase0.EXPECTED_SHA256
PRELIM=ROOT/'data'/'preliminary_eligible_incidents.csv.gz'
MEMBERSHIP=ROOT/'02_Dataset_and_Cohort'/'Preliminary_Membership_Fingerprint.json'
PRELIM_SHA='6670d9da9d2722296717e6cebc23b1cbd81fc5a58d909cc54296fbfbdfc0469d'
LOG=None; START=time.monotonic()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic_text(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f: f.write(s);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def save(p,obj):atomic_text(p,json.dumps(clean(obj),indent=2,sort_keys=True,allow_nan=False))
def csvsave(p,df):atomic_text(p,df.to_csv(index=False,float_format='%.17g'))
def log(s):
    msg=f'{datetime.datetime.now().isoformat(timespec="seconds")} | {s}'
    print(msg,flush=True)
    with LOG.open('a',encoding='utf-8') as f:f.write(msg+'\n');f.flush()
def status(s):atomic_text(OUT/'STATUS.txt',s+'\n')
def phase(name,files,fn,signature):
    marker=OUT/'checkpoints'/f'{name}.json';files=[Path(p) for p in files]
    if marker.exists():
        d=json.loads(marker.read_text()); expected={str(p.relative_to(OUT)):sha(p) for p in files if p.is_file()}
        if d['signature']!=signature or d['files']!=expected or len(expected)!=len(files):raise RuntimeError(f'{name}: checkpoint/input mismatch. Preserve output and investigate; do not overwrite.')
        log(f'{name}: verified, reused');return
    log(f'{name}: starting');fn()
    if not all(p.is_file() for p in files):raise RuntimeError(f'{name}: missing output')
    save(marker,{'signature':signature,'files':{str(p.relative_to(OUT)):sha(p) for p in files}});log(f'{name}: completed')
def paired(df,a,b,metric,group=None):
    k=['stream','history','seed','t']; q=df[df.config_id.isin([a,b])]
    p=q.pivot(index=k,columns='config_id',values=metric)
    if a not in p or b not in p:return {'n_streams':0}
    d=(p[a]-p[b]).dropna(); s=d.groupby(level='stream').mean(); n=len(s)
    m=float(s.mean()) if n else np.nan; half=float(student.ppf(.975,n-1)*s.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
    return dict(n_streams=n,n_paired_cells=len(d),mean=m,low=m-half,high=m+half,stream_differences=';'.join(f'{i}:{v:.8g}' for i,v in s.items()))
def archives():
    p=ORIGINAL/'reference_results/phase4/policy_daily.csv'; d=pd.read_csv(p,dtype={'stream':str}); assert len(d)==54600
    corrected=d.copy();
    k=['config_id','stream','classifier','history','seed']; corrected=corrected.sort_values(k+['t'])
    prior=corrected.groupby(k,sort=False).n_audit.shift(2); invalid=prior.eq(0)
    corrected.loc[invalid,['E2','E2_analytic_low','E2_analytic_high']]=np.nan
    csvsave(OUT/'archive/corrected_policy_daily.csv',corrected)
    save(OUT/'archive/E2_correction.json',{'invalid_rows':int(invalid.sum()),'by_arm':corrected.loc[invalid].groupby('config_id').size().to_dict(),'original_sha256':sha(p),'primary_metrics_unchanged':True})
    main=d[d.classifier.eq('SGD_original')];rows=[]
    for a,b in [(AD,x) for x in (*FIX,DE)]:
        for metric in METRICS:rows.append(dict(first=a,second=b,metric=metric,**paired(main,a,b,metric)))
    for (c,h),q in d.groupby(['classifier','history']):
        for metric in METRICS:
            rows.append(dict(classifier=c,history=h,first='fixed_100',second='fixed-priority',metric=metric,**paired(q,'fixed_100','fixed-priority',metric)))
    csvsave(OUT/'archive/paired_policy_contrasts.csv',pd.DataFrame(rows))
    f=main[main.config_id=='frozen-priority']; dr=f.groupby(['stream','history']).apply(lambda x:x.loc[x.t>=9,'AUROC'].mean()-x.loc[x.t<=3,'AUROC'].mean(),include_groups=False);cells=set(dr[dr<=-.03].index)
    drift=[]
    for metric in ['true_recall_normalized','AUROC']:
      for b in [DE,'fixed_100']:
       for period,q in [('early',main[main.t<=5]),('late',main[main.t>=6])]:
        for scope,z in [('all',q),('drift_present',q.loc[[x in cells for x in zip(q.stream,q.history)]])]:
         drift.append(dict(metric=metric,first=AD,second=b,period=period,scope=scope,**paired(z,AD,b,metric)))
    csvsave(OUT/'archive/drift_contrasts.csv',pd.DataFrame(drift))
    csvsave(OUT/'archive/frontier_with_conventional_recall.csv',main.groupby('config_id')[METRICS+['share','n_audit','n_reviewed']].mean().reset_index())
    m=corrected[(corrected.classifier=='SGD_original')&corrected.config_id.isin(['fixed_010','fixed_020','fixed_040',AD])].dropna(subset=['E2','T_last']);m=m.assign(bias=m.E2-m.T_last,abs_error=(m.E2-m.T_last).abs(),current_abs_error=(m.E2-m.true_recall_raw).abs(),covered=(m.T_last>=m.E2_analytic_low)&(m.T_last<=m.E2_analytic_high))
    csvsave(OUT/'archive/monitoring_by_stream.csv',m.groupby(['config_id','stream']).agg(n=('bias','size'),bias=('bias','mean'),MAE=('abs_error','mean'),current_MAE=('current_abs_error','mean'),coverage=('covered','mean')).reset_index())
    csvsave(OUT/'archive/monitoring_pooled.csv',m.groupby('config_id').agg(n=('bias','size'),bias=('bias','mean'),MAE=('abs_error','mean'),current_MAE=('current_abs_error','mean'),coverage=('covered','mean')).reset_index())
    a=paired(main,AD,'fixed_100','true_recall_normalized'); vals=np.array([float(v.split(':')[1]) for v in a['stream_differences'].split(';')]);sd=vals.std(ddof=1)
    csvsave(OUT/'archive/retrospective_precision.csv',pd.DataFrame([dict(hypothetical_streams=n,observed_between_stream_sd=sd,expected_half_width=student.ppf(.975,n-1)*sd/np.sqrt(n),margin=.01) for n in [5,6,8,10,12,15,20,30,50]]))
    dev=pd.read_csv(ORIGINAL/'reference_results/phase3/config_summary.csv');csvsave(OUT/'archive/development_config_summary.csv',dev)
    dev=dev[~dev.diagnostic.astype(bool)].copy(); dev['pareto_nondominated']=[not ((dev.J>=r.J)&(dev.mean_yield>=r.mean_yield)&((dev.J>r.J)|(dev.mean_yield>r.mean_yield))).any() for r in dev.itertuples()]; csvsave(OUT/'archive/development_pareto.csv',dev)


def find_source():
    if CFG.get('source_path'):
        p=Path(CFG['source_path']);p=p if p.is_absolute() else ROOT/p
        if not p.is_file():raise FileNotFoundError(p)
        candidates=[p]
    else:
        candidates=[ROOT/'data'/'GUIDE_Train.csv']
    candidates=[p for p in candidates if p.is_file()]
    for p in dict.fromkeys(candidates):
        log(f'Checking source hash: {p}');
        if sha(p)==EXPECTED:return p
        log(f'Source checksum mismatch: {p}; not used')
    return None

def ingest(src):
    from resumable_ingest import prepare
    config=json.loads((ORIGINAL/'experiment_config.json').read_text());config['incident_hash_modulo']=1
    base=OUT/'source/full'; base.mkdir(parents=True,exist_ok=True)
    path,info=prepare(src,base/'incidents.sqlite',config,source_sha256=EXPECTED,progress=log)
    f=pd.read_csv(path,dtype={'incident_key':str,'org_key':str});assert len(f)==707108, f'Full cohort mismatch {len(f)}'
    counts,assign,diag=phase0.build_splits(f);assert diag['status']=='PASS'
    assert int(counts.loc[counts.group!='dev','incidents'].sum())==529556
    csvsave(base/'counts.csv',counts);csvsave(base/'assignments.csv',assign);save(base/'splits.json',diag)
    reconstructed=(pd.util.hash_pandas_object(f.incident_key.astype('string'),index=False).to_numpy(dtype='uint64')%np.uint64(12))==0
    fields=['incident_key','org_key','ts','y']
    if PRELIM.exists():
        if sha(PRELIM)!=PRELIM_SHA:raise RuntimeError('Archived preliminary sample SHA-256 mismatch')
        old=pd.read_csv(PRELIM,usecols=fields,dtype={'incident_key':str,'org_key':str})
        membership_source='verified historical archive'
    else:
        old=f.loc[reconstructed,fields].copy()
        membership_source='reconstructed membership verified against historical fingerprint'
    canon=sorted((str(k),str(o),pd.Timestamp(t).tz_convert('UTC').isoformat(),int(y)) for k,o,t,y in old[fields].itertuples(index=False,name=None))
    fingerprint=hashlib.sha256(json.dumps(canon,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()
    if fingerprint!=json.loads(MEMBERSHIP.read_text(encoding='utf-8'))['canonical_membership_sha256']:
        raise RuntimeError('Preliminary membership does not match the historical fingerprint; provide the verified historical sample.')
    if len(old)!=59019 or old.incident_key.isna().any() or old.incident_key.duplicated().any() or f.incident_key.duplicated().any():raise RuntimeError('Preliminary or full sample incident keys failed uniqueness/count validation')
    old['prior_day']=pd.to_datetime(old.ts,utc=True).dt.strftime('%Y-%m-%d')
    prior_eval=set(old.loc[old.prior_day.isin(DAYS),'incident_key'])
    if len(prior_eval)!=52394:raise RuntimeError('Historical preliminary evaluation count mismatch')
    sampled=f.incident_key.isin(old.incident_key).to_numpy()
    matched=old.merge(f[['incident_key','org_key','ts','y']],on='incident_key',how='inner',suffixes=('_prior','_full'),validate='one_to_one')
    label_diff=int(matched.y_prior.ne(matched.y_full).sum());org_diff=int(matched.org_key_prior.ne(matched.org_key_full).sum())
    timestamp_diff=int(pd.to_datetime(matched.ts_prior,utc=True).ne(pd.to_datetime(matched.ts_full,utc=True)).sum())
    f['day']=pd.to_datetime(f.ts,utc=True).dt.strftime('%Y-%m-%d');f['bucket']=f.org_key.map(phase0.organization_bucket);f['prelim']=sampled
    f['prior_eval']=f.incident_key.isin(prior_eval)
    q=f[f.day.isin(DAYS)].copy();q['stream']=q.bucket.map(lambda b:'dev' if b==0 else str(b-1))
    def overlap_table(df,groups):
        result=df.groupby(groups).agg(incidents=('prelim','size'),overlap=('prelim','sum'),prior_evaluation_overlap=('prior_eval','sum')).reset_index()
        result['overlap_fraction']=result.overlap/result.incidents
        return result
    csvsave(base/'preliminary_overlap.csv',overlap_table(q,['stream']))
    csvsave(base/'preliminary_overlap_by_day.csv',overlap_table(q,['stream','day']))
    scopes=[('full_cohort',f),('current_development',q[q.bucket.eq(0)]),('current_evaluation',q[q.bucket.ne(0)])]+[(h+'_initial_training',f[f.day.lt(c)]) for h,c in HIST.items()]
    csvsave(base/'preliminary_overlap_scope.csv',pd.DataFrame([dict(scope=name,incidents=len(g),overlap=int(g.prelim.sum()),prior_evaluation_overlap=int(g.prior_eval.sum()),overlap_fraction=float(g.prelim.mean()) if len(g) else None) for name,g in scopes]))
    audit=dict(membership_source=membership_source,canonical_membership_sha256=fingerprint,archived_sample_sha256=PRELIM_SHA,archived_sample_count=len(old),archived_preliminary_evaluation_count=len(prior_eval),matched_incident_keys=len(matched),archived_keys_missing_from_full=len(old)-len(matched),reconstructed_count=int(reconstructed.sum()),archived_only_count=int((sampled&~reconstructed).sum()),reconstructed_only_count=int((reconstructed&~sampled).sum()),matched_label_disagreements=label_diff,matched_organization_disagreements=org_diff,matched_timestamp_disagreements=timestamp_diff)
    save(base/'preliminary_membership_verification.json',audit)
    if len(matched)!=len(old) or label_diff or org_diff or timestamp_diff:raise RuntimeError('Preliminary archive and full data provenance disagree; inspect preliminary_membership_verification.json before proceeding.')
    if not np.array_equal(sampled,reconstructed):log('WARNING: reconstructed membership differs from verified historical archive; exact archived keys used. See preliminary_membership_verification.json.')

    ev=q[q.bucket!=0].copy(); feasibility=[]
    for nstream in (5,8,10,12,15,20):
        z=ev.copy();z['new_stream']=z.org_key.map(lambda o:int.from_bytes(hashlib.sha256(('revision|'+str(o)).encode()).digest()[:8],'big')%nstream)
        counts2=z.groupby(['new_stream','day']).size().reindex(pd.MultiIndex.from_product([range(nstream),DAYS]),fill_value=0)
        totals=z.groupby('new_stream').size();dom=z.groupby(['new_stream','org_key']).size().groupby(level=0).max()/totals
        feasibility.append(dict(streams=nstream,min_daily_incidents=int(counts2.min()),streams_dominated=int((dom>.5).sum()),all_daily_at_least_100=bool((counts2>=100).all())))
    csvsave(base/'larger_stream_feasibility.csv',pd.DataFrame(feasibility))
    csvsave(base/'history_counts.csv',pd.DataFrame([dict(history=h,n=int((f.day<c).sum()),organizations=f.loc[f.day<c,'org_key'].nunique(),positives=int(f.loc[f.day<c,'y'].sum())) for h,c in HIST.items()]))
    f['prelim'].to_csv(base/'preliminary_membership.csv',index=False)

    save(base/'source_metadata.json',{'source_sha256':EXPECTED,'preliminary_overlap_definition':'Historical sample membership verified by archive or canonical fingerprint; separately identifies prior evaluation membership','preliminary_sample_sha256':PRELIM_SHA,'eligible':len(f),'sampled':int(sampled.sum()),'source_first':str(f.ts.min()),'source_last':str(f.ts.max())})

@lru_cache(maxsize=50000)
def hg_bounds(N,m,x):


    if m==0:return 0,N
    lo,hi=0,N
    while lo<hi:
        mid=(lo+hi)//2
        if hypergeom.sf(x-1,N,mid,m)>=.025:hi=mid
        else:lo=mid+1
    lower=lo;lo,hi=0,N
    while lo<hi:
        mid=(lo+hi+1)//2
        if hypergeom.cdf(x,N,mid,m)>=.025:lo=mid
        else:hi=mid-1
    return lower,lo

def interval(frame, exact=False):
    a=frame[frame.stratum=='audit'];p=frame[frame.stratum=='priority'];m=len(a)
    if not m:return (np.nan,np.nan,np.nan,np.nan,np.nan)
    e=monitoring_fix.estimate([frame],'E2');lo,hi=monitoring_fix.analytic_interval([frame],'E2')
    if not exact:return e,lo,hi,np.nan,np.nan
    N=round(m/float(a.pi.iloc[0]));pt=int((p.label*p.in_top).sum());po=int(p.label.sum())-pt
    at=int((a.label*a.in_top).sum());ao=int(a.label.sum())-at
    l1,u1=hg_bounds(N,m,at);l2,u2=hg_bounds(N,m,ao)
    lower=(pt+l1)/(pt+l1+po+u2) if pt+l1+po+u2 else 0.
    upper=(pt+u1)/(pt+u1+po+l2) if pt+u1+po+l2 else 1.
    return e,lo,hi,lower,upper

DATA=None; XMAP={}; TRAINMAP={}; DAYIDX={}; Y=None; JOBFINGER=None

def init_worker():
    global DATA, DAYIDX, Y
    p=OUT/'source/full/eligible_incidents.csv.gz';f=pd.read_csv(p,dtype={**{k:'string' for k in FEATURES},'incident_key':str,'org_key':str});f['day']=pd.to_datetime(f.ts,utc=True).dt.strftime('%Y-%m-%d');f['bucket']=f.org_key.map(phase0.organization_bucket)
    f['prelim']=pd.read_csv(OUT/'source/full/preliminary_membership.csv').prelim.to_numpy(bool);DATA=f;Y=f.y.to_numpy(int);DAYIDX={(str(int(b)-1),day):g.index.to_numpy(int) for (b,day),g in f[f.day.isin(DAYS)&f.bucket.ne(0)].groupby(['bucket','day'],sort=False)}

def matrix(features):
    k=tuple(features)
    if k not in XMAP:

        XMAP[k]=FeatureHasher(n_features=32768,input_type='dict',alternate_sign=False).transform(({n+'='+str(v):1. for n,v in zip(k,r)} for r in DATA[list(k)].itertuples(index=False,name=None))).tocsr()
    return XMAP[k]

def train_indices(history,variant,seed):
    key=(history,variant,seed if variant=='size_half' else 0)
    if key in TRAINMAP:return TRAINMAP[key]
    f=DATA; idx=np.flatnonzero(f.day.to_numpy()<HIST[history])
    if variant=='exclude_preliminary':idx=idx[~f.prelim.to_numpy()[idx]]
    if variant=='size_half':

        rng=np.random.default_rng(seed); keep=[]
        for _,g in f.iloc[idx].groupby(['org_key','day'],sort=True):
            ii=g.index.to_numpy();keep.extend(rng.choice(ii,max(1,len(ii)//2),replace=False))
        idx=np.sort(np.array(keep,dtype=int))
    TRAINMAP[key]=idx;return idx

def replay_job(job):
    f=DATA; scenario,stream,history,seed,arm,budget,delay,features,variant=job
    X=matrix(features);y=Y;train=train_indices(history,variant,seed)
    classifier='SGD_original';m=model_factory(classifier);m.fit(X[train],y[train]);rng=np.random.default_rng(seed)
    seen=set(f.org_key.iloc[train]);definition={d['id']:d for d in phase3.definitions()}.get(arm)
    if arm=='fixed_dev_share':definition=dict(id=arm,family='fixed',share=json.loads((ORIGINAL/'reference_results/phase3/selected_policies.json').read_text())['selections']['adaptive']['mean_share'])
    controller=phase3.Controller(definition); old_delay=phase3.DELAY;phase3.DELAY=delay
    queue=[];cohorts=[];truths=[];rows=[];groups=[]
    try:
      for t,day in enumerate(DAYS):
        idx=DAYIDX[(stream,day)]
        if variant=='exclude_preliminary':idx=idx[~f.prelim.to_numpy()[idx]]
        ready=[i for due,i in queue if due<=t];queue=[(due,i) for due,i in queue if due>t]
        if ready:m.partial_fit(X[ready],y[ready],classes=np.array([0,1]))
        scores=m.predict_proba(X[idx])[:,1]; yy=y[idx];truth=phase4._truth(yy,scores);truths.append(truth)

        if definition['family']=='adaptive' and t<delay:
            share=.50;controller.previous=share;signal=np.nan;src=None
        else:share,signal,_,src=controller.step(t,cohorts)
        if src is not None and src+delay>t:raise AssertionError('Future signal')
        choice='priority' if share==0 else ('random' if share==1 else 'priority_audit')
        selected,pi,flags,b=select_review(choice,scores,budget,share,rng);rank=np.empty(len(idx),int);rank[np.lexsort((np.arange(len(idx)),-scores))]=np.arange(1,len(idx)+1)
        c=pd.DataFrame({'index':selected,'rank':rank[selected],'stratum':np.where(flags,'audit','priority'),'pi':pi,'label':yy[selected],'in_top':(rank[selected]<=truth['k']).astype(int)})
        cohorts.append((t,c));queue.extend((t+delay,int(i)) for i in idx[selected]);released=t-delay
        e,lo,hi,exlo,exhi=interval(cohorts[released][1], exact=(scenario=='baseline_replay' and arm in ('fixed_010','fixed_020','fixed_040',AD))) if released>=0 else (np.nan,)*5
        rows.append(dict(scenario=scenario,stream=stream,history=history,seed=seed,config_id=arm,t=t,day=day,budget=budget,delay=delay,train_n=len(train),train_organizations=len(seen),n=len(idx),positives=truth['positives'],true_recall_normalized=truth['normalized'],true_recall_raw=truth['recall'],AUROC=truth['AUROC'],AP=truth['AP'],precision_at_k=truth['precision_at_k'],yield_immediate=float(yy[selected].mean()),share=share,n_audit=int(flags.sum()),n_reviewed=b,n_audit_positives=int(yy[selected][flags.astype(bool)].sum()),released_n_audit=len(cohorts[released][1].loc[cohorts[released][1].stratum=='audit']) if released>=0 else np.nan,released_audit_positives=int(cohorts[released][1].loc[cohorts[released][1].stratum=='audit','label'].sum()) if released>=0 else np.nan,E2=e,E2_analytic_low=lo,E2_analytic_high=hi,E2_exact_low=exlo,E2_exact_high=exhi,T_last=truths[released]['recall'] if released>=0 else np.nan))
        if scenario=='baseline_replay':
            is_seen=f.org_key.iloc[idx].isin(seen).to_numpy()
            for name,mask in [('seen_initial_history',is_seen),('unseen_initial_history',~is_seen)]:
                if not mask.any():continue

                pos=int(yy[mask].sum());cap=int(yy[mask&(rank<=truth['k'])].sum()); r=yy[mask];s=scores[mask]
                groups.append(dict(stream=stream,history=history,seed=seed,config_id=arm,t=t,group=name,n=int(mask.sum()),positives=pos,captured=cap,raw_recall=cap/pos if pos else np.nan,AUROC=roc_auc_score(r,s) if len(np.unique(r))==2 else np.nan))
      return {'job':job,'rows':rows,'groups':groups}
    finally:phase3.DELAY=old_delay

def joblist():
    jobs=[]; seeds=CFG['seeds'];base=(.08,2);subset=('fixed_000','fixed_020','fixed_040','fixed_100',DE,AD)
    def add(name,arms,b,d,features=FEATURES,variant='original',histories=tuple(HIST)):
        for stream in map(str,range(5)):
         for h in histories:
          for seed in seeds:
           for arm in arms:jobs.append([name,stream,h,seed,arm,b,d,list(features),variant])
    add('baseline_replay',POLICIES+('fixed_dev_share',),*base)
    for b,d in CFG['budget_delay_sensitivity']:add(f'budget{int(b*100):02d}_delay{d}',subset,b,d)
    add('ablation_no_entity_role',subset,*base,[x for x in FEATURES if x not in ('EntityType','EvidenceRole')])
    add('ablation_detector_category',subset,*base,['DetectorId','Category'])
    add('exclude_preliminary',subset,*base,variant='exclude_preliminary')
    add('controlled_half_expanded',subset,*base,variant='size_half',histories=('expanded',))
    return jobs

def execute_jobs(signature):
    jobs=joblist();cp=OUT/'checkpoints/trajectories';cp.mkdir(parents=True,exist_ok=True)
    def key(j):return hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24]
    def valid(j):
        p=cp/(key(j)+'.json')
        if not p.exists():return False
        x=json.loads(p.read_text());payload=x.get('payload');digest=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if x.get('signature')!=signature or x.get('digest')!=digest or payload.get('job')!=j or len(payload.get('rows',[]))!=13:raise RuntimeError(f'Invalid checkpoint {p}; preserve and investigate')
        return True
    todo=[j for j in jobs if not valid(j)];total=len(jobs);done=total-len(todo); initial=done;st=time.monotonic()
    mem=psutil.virtual_memory().available/(1024**3);workers=max(1,min(int(CFG['max_workers']),os.cpu_count() or 1,int(mem//3) or 1));log(f'Trajectories {done}/{total}; pending {len(todo)}; CPU workers {workers}; available RAM {mem:.1f} GiB')
    if todo:
      with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as ex:
        it=iter(todo);pending={}
        def submit():
            j=next(it,None)
            if j is not None:pending[ex.submit(replay_job,j)]=j
        for _ in range(workers):submit()
        while pending:
            complete,_=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
            for fut in complete:
                j=pending.pop(fut);x=clean(fut.result());digest=hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest();save(cp/(key(j)+'.json'),dict(signature=signature,digest=digest,payload=x));done+=1;submit()
            elapsed=time.monotonic()-st;eta=(total-done)*elapsed/(done-initial) if done>initial else None
            line=f'Completed {done}/{total}; pending {total-done}; session elapsed {elapsed/60:.1f} min; ETA {eta/3600:.2f} h' if eta is not None else f'Completed {done}/{total}; pending {total-done}; elapsed {elapsed/60:.1f} min; ETA awaiting measured throughput'
            log(line);status(line)
    rows=[];groups=[]
    for j in jobs:
        assert valid(j);x=json.loads((cp/(key(j)+'.json')).read_text())['payload'];rows.extend(x['rows']);groups.extend(x['groups'])
    return pd.DataFrame(rows),pd.DataFrame(groups)

def summarize(d,g):
    csvsave(OUT/'experiments/daily_metrics.csv',d);csvsave(OUT/'experiments/organization_subgroups_daily.csv',g)
    csvsave(OUT/'experiments/policy_summary.csv',d.groupby(['scenario','history','config_id'])[METRICS+['share','n_audit','n_reviewed','train_n','train_organizations']].mean().reset_index())
    contrasts=[]
    for (scenario,h),q in d.groupby(['scenario','history']):
        for b in q.config_id.unique():
            if b==AD:continue
            for m in METRICS:contrasts.append(dict(scenario=scenario,history=h,first=AD,second=b,metric=m,**paired(q,AD,b,m)))
    csvsave(OUT/'experiments/paired_contrasts.csv',pd.DataFrame(contrasts))
    if len(g):csvsave(OUT/'experiments/organization_subgroups_summary.csv',g.groupby(['history','config_id','group']).agg(n=('n','sum'),positives=('positives','sum'),captured=('captured','sum'),mean_daily_recall=('raw_recall','mean'),AUROC=('AUROC','mean')).reset_index())
    eligible=d[d.T_last.notna()].copy(); eligible['E2_defined']=eligible.E2.notna(); eligible['analytic_defined']=eligible.E2_analytic_low.notna()&eligible.E2_analytic_high.notna(); eligible['exact_defined']=eligible.E2_exact_low.notna()&eligible.E2_exact_high.notna()
    csvsave(OUT/'experiments/monitoring_defined_counts.csv',eligible.groupby(['scenario','config_id','stream']).agg(released_cohorts=('T_last','size'),E2_defined=('E2_defined','sum'),analytic_defined=('analytic_defined','sum'),exact_defined=('exact_defined','sum')).reset_index())
    m=d.dropna(subset=['T_last','E2']).copy();m['bias']=m.E2-m.T_last;m['MAE']=m.bias.abs();m['current_MAE']=(m.E2-m.true_recall_raw).abs()
    for k in ['analytic','exact']:
        m[k+'_covered']=np.where(m['E2_'+k+'_low'].notna() & m['E2_'+k+'_high'].notna(),((m.T_last>=m['E2_'+k+'_low'])&(m.T_last<=m['E2_'+k+'_high'])).astype(float),np.nan);m[k+'_width']=m['E2_'+k+'_high']-m['E2_'+k+'_low']
    csvsave(OUT/'experiments/interval_comparison.csv',m.groupby(['scenario','config_id','stream']).agg(n=('bias','size'),bias=('bias','mean'),MAE=('MAE','mean'),current_MAE=('current_MAE','mean'),analytic_coverage=('analytic_covered','mean'),exact_coverage=('exact_covered','mean'),analytic_width=('analytic_width','mean'),exact_width=('exact_width','mean')).reset_index())
    diag=m[(m.scenario=='baseline_replay')&m.config_id.isin(['fixed_010','fixed_020','fixed_040',AD])].copy(); diag['audit_size_band']=pd.cut(diag.released_n_audit,[-1,49,99,199,np.inf],labels=['0-49','50-99','100-199','200+']);diag['audit_positive_band']=pd.cut(diag.released_audit_positives,[-1,0,4,19,np.inf],labels=['0','1-4','5-19','20+'])
    for col in ['audit_size_band','audit_positive_band']:
        csvsave(OUT/f'experiments/monitoring_diagnostic_{col}.csv',diag.groupby(['config_id',col],observed=True).agg(n=('T_last','size'),analytic_coverage=('analytic_covered','mean'),exact_coverage=('exact_covered','mean'),analytic_width=('analytic_width','mean'),exact_width=('exact_width','mean'),MAE=('MAE','mean')).reset_index())

    a=pd.read_csv(ORIGINAL/'reference_results/phase4/policy_daily.csv',dtype={'stream':str});a=a[a.classifier=='SGD_original'];keys=['stream','history','seed','t','config_id'];q=d[(d.scenario=='baseline_replay')&d.config_id.isin(POLICIES)].merge(a,on=keys,suffixes=('_new','_archived'),validate='one_to_one');res=[]
    for col in METRICS:res.append(dict(metric=col,n=len(q),mean_abs_difference=(q[col+'_new']-q[col+'_archived']).abs().mean(),max_abs_difference=(q[col+'_new']-q[col+'_archived']).abs().max()))
    csvsave(OUT/'experiments/baseline_replay_agreement.csv',pd.DataFrame(res))

    q=d[(d.history=='expanded')&d.scenario.isin(['controlled_half_expanded','baseline_replay'])].copy();r=[]
    for arm,z in q.groupby('config_id'):
        z=z.copy();z['config_id']=z.scenario
        for m in METRICS:r.append(dict(policy=arm,metric=m,**paired(z,'controlled_half_expanded','baseline_replay',m)))
    csvsave(OUT/'experiments/controlled_history_contrasts.csv',pd.DataFrame(r))

def validate_local():

    command=[sys.executable,'-m','pytest','-q','--disable-warnings',str(ORIGINAL/'tests'),str(REV/'test_revision.py')]
    log('Running software tests on synthetic fixtures before scientific analyses')
    p=OUT/'logs/local_validation.txt'
    with p.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen(command,cwd=ORIGINAL,stdout=f,stderr=subprocess.STDOUT)
        st=time.monotonic()
        while proc.poll() is None:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:log(f'Software validation running; elapsed {(time.monotonic()-st)/60:.1f} min; details in local_validation.txt')
    if proc.returncode:raise RuntimeError('Local software validation failed: '+str(p))
    log('Software validation passed (see local_validation.txt)')

def main():
    global LOG
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True);LOG=OUT/'logs'/f'run_{datetime.datetime.now():%Y%m%d_%H%M%S}.log'

    lock=(OUT/'run.lock').open('a+b'); lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    if os.name=='nt':
        import msvcrt
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('Another revision run is active')
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    else:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        log('Estimated full-run duration: 12–48 hours (historical planning range, not a machine-specific prediction).')
        status('STARTED');log('Original code and archive verification; no original files will be changed.')
        subprocess.run([sys.executable,str(ROOT/'Verify_Package.py')],cwd=ROOT,check=True)
        versions=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True);sig=hashlib.sha256((sha(REV/'run_revision.py')+sha(REV/'settings.json')+sha(REV/'resumable_ingest.py')+sha(REV/'monitoring_fix.py')+sha(REV/'test_revision.py')+sha(ROOT/'MANIFEST_SHA256.csv')+sha(MEMBERSHIP)+(sha(PRELIM) if PRELIM.exists() else 'fingerprint')+versions).encode()).hexdigest()
        save(OUT/'environment.json',{'python':sys.version,'platform':platform.platform(),'logical_cpus':os.cpu_count(),'ram_gib':psutil.virtual_memory().total/(1024**3),'pip_freeze':versions,'signature':sig,'note':'New revision environment, not proof of original execution versions.'})
        phase('local_validation',[OUT/'logs/local_validation.txt'],validate_local,sig)
        names=['corrected_policy_daily.csv','E2_correction.json','paired_policy_contrasts.csv','drift_contrasts.csv','frontier_with_conventional_recall.csv','monitoring_by_stream.csv','monitoring_pooled.csv','retrospective_precision.csv','development_config_summary.csv','development_pareto.csv']
        phase('archive',[OUT/'archive'/n for n in names],archives,sig)
        src=find_source()
        if src is None:
            (ROOT/'data').mkdir(exist_ok=True);status('PARTIAL COMPLETE: archive analyses finished. Authentic GUIDE_Train.csv not found. Copy the original file into data/ and double-click Run_Post_Hoc_Replays.bat again.');log((OUT/'STATUS.txt').read_text());return 2
        if shutil.disk_usage(OUT).free<8*1024**3:raise RuntimeError('At least 8 GiB free disk space required for generated data and checkpoints')
        files=['eligible_incidents.csv.gz','Data_Integrity_Report.json','counts.csv','assignments.csv','splits.json','preliminary_overlap.csv','preliminary_overlap_by_day.csv','preliminary_overlap_scope.csv','preliminary_membership_verification.json','history_counts.csv','preliminary_membership.csv','source_metadata.json','larger_stream_feasibility.csv']
        phase('source',[OUT/'source/full'/n for n in files],lambda:ingest(src),sig+EXPECTED)
        dsig=hashlib.sha256((sig+sha(OUT/'source/full/eligible_incidents.csv.gz')+sha(OUT/'source/full/preliminary_membership.csv')).encode()).hexdigest()
        names=['daily_metrics.csv','organization_subgroups_daily.csv','policy_summary.csv','paired_contrasts.csv','organization_subgroups_summary.csv','interval_comparison.csv','baseline_replay_agreement.csv','controlled_history_contrasts.csv','monitoring_defined_counts.csv','monitoring_diagnostic_audit_size_band.csv','monitoring_diagnostic_audit_positive_band.csv']
        phase('experiments',[OUT/'experiments'/n for n in names],lambda:summarize(*execute_jobs(dsig)),dsig)
        agreement=pd.read_csv(OUT/'experiments/baseline_replay_agreement.csv')
        mismatch=bool((agreement.max_abs_difference>1e-8).any())
        if mismatch:log('WARNING: baseline replay differs from archived output; investigate before interpreting sensitivity analyses.')
        save(OUT/'RESULT_MANIFEST.json',{str(p.relative_to(OUT)):sha(p) for d in ['archive','experiments'] for p in sorted((OUT/d).glob('*')) if p.is_file()})
        import zipfile
        bundle=OUT/'Revision_Results_For_Review.zip';tmp=bundle.with_suffix('.zip.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for name in ['archive','experiments']:
                for p in sorted((OUT/name).glob('*')):
                    if p.is_file():z.write(p,str(p.relative_to(OUT)))
            for name in ['Data_Integrity_Report.json','history_counts.csv','preliminary_overlap.csv','preliminary_overlap_by_day.csv','preliminary_overlap_scope.csv','preliminary_membership_verification.json','larger_stream_feasibility.csv','source_metadata.json','splits.json','counts.csv']:
                p=OUT/'source/full'/name;z.write(p,str(p.relative_to(OUT)))
            for name in ['environment.json','RESULT_MANIFEST.json','logs/local_validation.txt']:
                z.write(OUT/name,name)
        os.replace(tmp,bundle)
        status('COMPLETE WITH BASELINE DISCREPANCY: investigate baseline_replay_agreement.csv before interpreting new results.' if mismatch else 'COMPLETE: archive and reviewer-requested experiments finished. Review baseline agreement and all tables before interpreting.');log((OUT/'STATUS.txt').read_text());print('\a',end='',flush=True);return 0
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()
if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:sys.exit(main())
    except Exception:
        msg=traceback.format_exc();print(msg,flush=True)
        if LOG:
            with LOG.open('a',encoding='utf-8') as f:f.write(msg)
        status('ERROR: '+msg);sys.exit(1)
