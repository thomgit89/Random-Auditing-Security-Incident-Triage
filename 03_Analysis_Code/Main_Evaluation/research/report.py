from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import sha,dump

def finalize(out,config):
    out=Path(out);fig=out/'figures';fig.mkdir(exist_ok=True)
    s=pd.read_csv(out/'descriptive_policy_summary.csv');p=pd.read_csv(out/'policy_period_performance.csv')
    delay=1 if 1 in config['delays_in_replay_periods'] else config['delays_in_replay_periods'][0]
    for metric,name,title in [('recall_at_evaluation_budget','Population_Recall_Through_Time','Incident-level recall at fixed escalation budget'),('reviewed_minus_population_tpr','Reviewed_vs_Population_Gap','Reviewed-only minus population TPR')]:
        sub=p[p.delay_periods==delay].groupby(['period','arm'])[metric].mean().reset_index()
        pick=['random_naive','priority_naive','priority_audit_naive','frozen_priority','uncertainty_naive']
        fig0,ax=plt.subplots(figsize=(10,5))
        for a in pick:
            q=sub[sub.arm==a]
            if len(q):ax.plot(pd.to_datetime(q.period),q[metric],marker='o',markersize=2.5,linewidth=1.3,label=a)
        ax.set(title=title,xlabel='UTC replay calendar day',ylabel=metric.replace('_',' '))
        ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
        fig0.autofmt_xdate();fig0.tight_layout();fig0.savefig(fig/(name+'.png'),dpi=220);fig0.savefig(fig/(name+'.pdf'));plt.close(fig0)
    h=pd.read_csv(out/'exploratory_policy_contrasts.csv')
    fig0,ax=plt.subplots(figsize=(9,3))
    ys=list(range(len(h)));xx=h.mean_difference.to_numpy()
    ax.axvline(0,color='black',ls='--',lw=1)
    ax.scatter(xx,ys,zorder=3)
    for i,z in enumerate(h.itertuples(index=False)):
        ax.plot([getattr(z,'block4_ci_low'),getattr(z,'block4_ci_high')],[i,i],lw=3)
    ax.set(yticks=ys,yticklabels=h.contrast.str.replace('_',' ',regex=False).str.slice(0,44),xlabel='Exploratory paired daily metric difference',title='Retained contrasts after temporal amendment (exploratory)')
    fig0.tight_layout();fig0.savefig(fig/'Paired_Policy_Contrasts.png',dpi=220);fig0.savefig(fig/'Paired_Policy_Contrasts.pdf');plt.close(fig0)

    derived=[x for x in out.rglob('*') if x.is_file() and not x.name.startswith('Output_SHA256_') and 'incident_store.sqlite3' not in x.name]
    manifest=pd.DataFrame([dict(relative_file=str(x.relative_to(out)),sha256=sha(x),bytes=x.stat().st_size) for x in sorted(derived)])
    manifest.to_csv(out/'Output_SHA256_Manifest.csv',index=False)
    dump(out/'Output_Manifest_Summary.json',dict(file_count=len(manifest),note='Manifest covers all files existing before completion report/verification rerun and is not an immutable whole-run cryptographic attestation.'))
