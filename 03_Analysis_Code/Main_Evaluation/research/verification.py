"""Independent cross-file algebra and schedule audit (not proof of validity/novelty)."""
from pathlib import Path
import numpy as np
import pandas as pd
from .common import sha,dump


def verify(out,config):
    out=Path(out); checks=[];errors=[]
    def ck(ok,name,detail=''):
        checks.append(dict(check=name,passed=bool(ok),detail=str(detail)[:220]))
    try:
        p=pd.read_csv(out/'policy_period_performance.csv')
        s=pd.read_csv(out/'feedback_selection_log.csv.gz')
        r=pd.read_csv(out/'feedback_release_schedule.csv.gz')
        a=pd.read_csv(out/'descriptive_policy_summary.csv')
        h=pd.read_csv(out/'exploratory_policy_contrasts.csv')
        required=['arm','seed','delay_periods','period','n_incidents','n_reviewed','n_reviewed_tp','n_positive','n_tp','topk_captured','n_review','recall_at_evaluation_budget','precision_at_evaluation_budget','audit_count']
        ck(all(x in p.columns for x in required),'period_required_columns')
        ck((p.n_positive==p.n_tp).all(),'identical_full_population_positive_denominators')
        ck((p.n_reviewed<=p.n_incidents).all(),'review_capacity_within_population')
        ck((p.n_reviewed_tp<=p.n_tp).all(),'reviewed_tp_within_population_tp')
        ck((p.topk_captured<=p.n_positive).all(),'capture_within_population_positive')
        ck(np.allclose(p.precision_at_evaluation_budget,p.topk_captured/p.n_review,equal_nan=True),'recalculate_precision')
        ck(np.allclose(p.recall_at_evaluation_budget,p.topk_captured/p.n_positive.replace({0:np.nan}),equal_nan=True),'recalculate_population_recall')
        ck((p.audit_count<=p.n_reviewed).all(),'audit_not_greater_than_total_review')
        ck(len(p)==len(config['arms'])*len(config['seeds'])*len(config['delays_in_replay_periods'])*p.period.nunique(),'complete_policy_period_grid')
        ck(len(s)==int(p.n_reviewed.sum()),'selected_incidents_match_period_reviews')
        ck(len(r)==len(s),'one_release_schedule_per_review')
        t_by_period=dict(zip(sorted(p.period.unique()),range(p.period.nunique())))
        r_t=r.review_period.map(t_by_period)
        ck(r_t.notna().all() and (r.release_period==r_t+1+r.delay_periods).all(),'exact_feedback_release_t_plus_one_plus_delay')
        ck((r.release_period>r_t).all(),'feedback_always_released_after_prediction')
        ck((p[p.arm=='frozen_priority'].training_labels_seen==0).all(),'frozen_baseline_never_trained_on_feedback')
        expected_days=pd.date_range(config['temporal_protocol']['development_end_exclusive'],periods=int((pd.Timestamp(config['temporal_protocol']['replay_end_exclusive'])-pd.Timestamp(config['temporal_protocol']['development_end_exclusive'])).days),freq='D').strftime('%Y-%m-%d').tolist()
        ck(sorted(p.period.unique())==expected_days,'all_frozen_replay_calendar_days')
        ck(s.selection_probability.gt(0).all() and s.selection_probability.le(1).all(),'nonzero_valid_inclusion_probabilities')
        ck(((s.randomized_audit==1) & ~(s.arm.str.contains('_audit')|s.arm.str.startswith('random_'))).sum()==0,'randomized_audit_only_in_audit_policy')
        seen=p.groupby(['arm','seed','delay_periods']).training_labels_seen.apply(lambda x:x.diff().fillna(0).ge(0).all())
        ck(seen.all(),'released_training_label_count_nondecreasing')
        for _,z in a.iterrows():
            rows=p[(p.arm==z.arm)&(p.delay_periods==z.delay_periods)]
            ck(np.isclose(z.mean_population_recall_at_budget,rows.recall_at_evaluation_budget.mean(),equal_nan=True),'recalculate_summary_recall_'+str(z.arm)+'_'+str(z.delay_periods))
            ck(int(z.total_reviews)==int(rows.n_reviewed.sum()),'recalculate_summary_workload_'+str(z.arm)+'_'+str(z.delay_periods))
        for _,z in h.iterrows():
            s0=p[p.delay_periods==z.primary_delay_periods].pivot(index=['period','seed'],columns='arm',values=z.metric)[[z['first'],z['second']]].dropna()
            diff=(s0[z['first']]-s0[z['second']]).groupby(level=0).mean()
            ck(np.isclose(z.mean_difference,diff.mean()) and z.n_calendar_day_blocks==len(diff),'recalculate_primary_contrast_'+z.contrast)

        q=p.groupby(['seed','delay_periods','period']).agg(min_pop=('n_incidents','min'),max_pop=('n_incidents','max'),min_tp=('n_tp','min'),max_tp=('n_tp','max'))
        ck((q.min_pop==q.max_pop).all() and (q.min_tp==q.max_tp).all(),'identical_underlying_stream_across_policy_arms')
        ck((p[['population_auc','population_ap']].dropna()>=0).all().all(),'population_metrics_nonnegative')


        from collections import defaultdict
        import gzip,csv
        rec=defaultdict(lambda:np.zeros(8,dtype=np.int64))
        with gzip.open(out/'raw_decision_predictions.csv.gz','rt',encoding='utf8') as handle:
            for row in csv.DictReader(handle):
                k=(row['arm'],int(row['seed']),int(row['delay_periods']),row['period'])
                a=rec[k];yy=int(row['evaluation_label']);review=int(row['selected_for_review'])
                a[0]+=1;a[1]+=yy;a[2]+=review;a[3]+=review*yy
                a[4]+=int(row['in_evaluation_topk']);a[5]+=int(row['in_evaluation_topk'])*yy
                a[6]+=int(row['model_predicts_tp_at_half'])*yy
                a[7]+=review*int(row['model_predicts_tp_at_half'])*yy
                if not 0<=float(row['model_score'])<=1:
                    errors.append('Invalid model score in prediction trace')
        ck(len(rec)==len(p),'all_policy_periods_in_prediction_trace')
        for q in p.itertuples(index=False):
            k=(q.arm,int(q.seed),int(q.delay_periods),q.period)
            if k not in rec:
                ck(False,'trace_missing_'+str(k));continue
            a=rec[k]
            ck(int(q.n_incidents)==a[0] and int(q.n_tp)==a[1] and int(q.n_reviewed)==a[2] and int(q.n_reviewed_tp)==a[3] and int(q.n_review)==a[4] and int(q.topk_captured)==a[5],'full_recalculate_'+str(k))
            if a[1] and a[3]:
                ck(np.isclose(q.population_tpr_at_half,a[6]/a[1]) and np.isclose(q.reviewed_tpr_at_half,a[7]/a[3]),'tpr_recalculate_'+str(k))
    except Exception as ex:
        errors.append(type(ex).__name__+': '+str(ex))
    result=dict(verdict='PASS' if not errors and checks and all(x['passed'] for x in checks) else 'FAIL',checks_passed=sum(x['passed'] for x in checks),checks_total=len(checks),errors=errors,failed_checks=[x for x in checks if not x['passed']],scope='ENGINEERING_AND_RECALCULATION_ONLY; NOT EVIDENCE_OF_FIELD_CAUSALITY_OR_SCIENTIFIC_NOVELTY')
    dump(out/'Independent_Verification_Report.json',result)
    pd.DataFrame(checks).to_csv(out/'Independent_Verification_Checklist.csv',index=False)
    return result
