"""Recompute the result tables of the manuscript from the daily records and compare them with the printed values.

Inputs  : ../05_Main_Evaluation_Results/daily_records_main_evaluation.csv.gz
          ../06_Post_Hoc_Replay_Results/daily_records_post_hoc_replays.csv.gz
          ../06_Post_Hoc_Replay_Results/daily_records_organization_subgroups.csv.gz
          reported_values.csv (values printed in the manuscript, extracted from its LaTeX source)
Outputs : Verification_Results.csv (every comparison) and Verification_Summary.txt
No model is trained and no incident data are needed.
"""
import itertools,math,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as T
H=Path(__file__).resolve().parent;P=H.parent
d=pd.read_csv(P/'05_Main_Evaluation_Results/daily_records_main_evaluation.csv.gz',low_memory=False,dtype={'stream':str})
x=pd.read_csv(P/'06_Post_Hoc_Replay_Results/daily_records_post_hoc_replays.csv.gz',low_memory=False,dtype={'stream':str})
AD,F0,F1,F2,F4,FR,DE,CO='adaptive_EWMA_tau35_k2p0','fixed_000','fixed_010','fixed_020','fixed_040','fixed_100','decay_linear_a50_T06','fixed_dev_share'
NR,RR,AU,AP,Y='true_recall_normalized','true_recall_raw','AUROC','AP','yield_immediate';POL=[F0,F1,F2,F4,FR,DE,AD];HI=['short','expanded'];CL=['SGD_original','SGD_regularized','MultinomialNB'];K=['stream','history','seed','t']
g=d[d.classifier==CL[0]];base=x[x.scenario=='baseline_replay']
def con(q,a,b,m,h=None,keep=None):
    """Paired difference a-b: mean per stream, then mean and 95% t-interval over streams."""
    q=q[q.config_id.isin([a,b])]
    if h:q=q[q.history==h]
    if keep is not None:q=q[keep(q)]
    p=q.pivot(index=K,columns='config_id',values=m);s=(p[a]-p[b]).groupby('stream').mean();w=T.ppf(.975,len(s)-1)*s.std(ddof=1)/math.sqrt(len(s));return s.mean(),s.mean()-w,s.mean()+w,s
c3=lambda r:list(r[:3])
R={}
p1,p2=con(g,AD,FR,NR),con(g,AD,DE,NR);R['primary']=[list(p1[3])+c3(p1),list(p2[3])+c3(p2)]
R['historytests']=[c3(r)+[(r[3]>0).sum(),5] for h in HI for r in (con(g,AD,FR,NR,h),con(g,AD,DE,NR,h))]
no13=lambda q:~((q.stream=='3')&(q.day=='2024-06-13'))
def sens(b,r):
    l=[r[3].drop(s).mean() for s in r[3].index];o=[con(g,AD,b,NR,keep=lambda q:q.t!=t)[0] for t in range(13)];return [r[0],con(g,AD,b,NR,keep=no13)[0],min(l),max(l),min(o),max(o)]
R['sensitivity']=[sens(FR,p1),sens(DE,p2)]
def mon(z):
    e=z.E2-z['T_last'];return [e.mean(),e.abs().mean(),(z.E2-z.true_recall_raw).abs().mean(),((z.E2_analytic_low<=z['T_last'])&(z['T_last']<=z.E2_analytic_high)).mean()]
MP=[F1,F2,F4,AD];m=g[g['T_last'].notna()];rows=[];R['monitorstream']=[]
for a in MP:
    z=m[m.config_id==a];s=[mon(q) for _,q in z.groupby('stream')];o=mon(z);R['monitorstream']+=s;b=max((v[0] for v in s),key=abs);rows.append([(z.E0-z['T_last']).mean(),o[0],b,o[1],o[2],o[3],min(v[3] for v in s)])
R['monitor']=rows
R['controls']=[];R['direct']=[]
for c in CL:
    z=d[d.classifier==c]
    for h in HI:
        for a,b in (('fixed-priority','frozen-priority'),(FR,'frozen-random')):r=con(z,a,b,NR,h);R['controls'].append(c3(r)+[(r[3]>0).sum(),5])
        R['direct'].append(sum((c3(con(z,FR,'fixed-priority',k,h)) for k in (NR,RR,AU,Y)),[]))
R['tradeoff']=[list(g[g.config_id==a][['share',NR,RR,AU,Y]].mean()) for a in POL]
R['paired']=[sum((c3(con(g,AD,a,k)) for k in (NR,RR,AU,Y)),[]) for a in POL[:-1]]
R['secondaryfrontier']=[list(d[(d.classifier==c)&(d.config_id==a)][[NR,Y,AU]].mean()) for c in CL[1:] for a in (F0,F2,FR,DE,AD)]
f=g[g.config_id=='frozen-priority'].groupby(['stream','history','t']).AUROC.mean().unstack();dr=f[[9,10,11,12]].mean(axis=1)-f[[0,1,2,3]].mean(axis=1);R['drift']=[[dr[(str(s),h)]] for s in range(5) for h in HI]
cells=set(dr[dr<=-.03].index);R['earlylate']=[]
for b in (DE,FR):
    for w in (lambda q:q.t<6,lambda q:q.t>=6):
        for k in (w,lambda q,w=w:w(q)&pd.Series([v in cells for v in zip(q.stream,q.history)],index=q.index)):
            r=[con(g,AD,b,v,keep=k) for v in (NR,AU)];R['earlylate'].append([len(r[0][3])]+c3(r[0])+c3(r[1]))
R['const']=[c3(con(base,AD,CO,k,'short'))+c3(con(base,AD,CO,k,'expanded')) for k in (NR,RR,AU,AP,Y)]
R['interval']=[]
b=base[base['T_last'].notna()]
for a in MP:
    z=b[b.config_id==a];row=[]
    for u,v in (('E2_analytic_low','E2_analytic_high'),('E2_exact_low','E2_exact_high')):
        c=((z[u]<=z['T_last'])&(z['T_last']<=z[v]));s=c.groupby(z.stream).mean();row+=[c.mean(),s.min(),s.max(),(z[v]-z[u]).mean()]
    R['interval'].append(row)
R['rawstream']=[list(g[g.config_id==a].groupby('stream')[RR].mean()) for a in POL]
R['june13']=[sum(([z[k].mean(),z[no13(z)][k].groupby(z.stream).mean().mean()] for k in (NR,AU,Y)),[]) for a in POL for z in [g[g.config_id==a]]]
R['june13b']=[[con(z,a,b_,NR,h,k)[0] for a,b_ in (('fixed-priority','frozen-priority'),(FR,'frozen-random')) for k in (None,no13)] for c in CL for h in HI for z in [d[d.classifier==c]]]
rg=[con(g,AD,a,NR)[3] for a in (F0,F1,F2,F4,FR)];fx=g[g.config_id.isin([F0,F1,F2,F4,FR])].groupby(['stream','config_id'])[NR].mean().unstack();ad=g[g.config_id==AD].groupby('stream')[NR].mean();best=fx.max(axis=1)-ad;vr=fx[FR]-ad;R['regret']=[list(vr),list(best),list(13*vr),list(13*best)]
half=x[x.scenario=='controlled_half_expanded'];full=base[base.history=='expanded'];R['half']=[]
for a in (F0,F2,F4,FR,DE,AD):
    row=[]
    for k in (NR,RR,AU,Y):
        s=(half[half.config_id==a].set_index(['stream','seed','t'])[k]-full[full.config_id==a].set_index(['stream','seed','t'])[k]).groupby('stream').mean();w=T.ppf(.975,4)*s.std(ddof=1)/math.sqrt(5);row+=[s.mean(),s.mean()-w,s.mean()+w]
    R['half'].append(row)
j=g[g.config_id.isin(POL)].merge(base[base.config_id.isin(POL)],on=['config_id']+K,suffixes=('_m','_p'));R['agreement']=[]
for a in POL:
    q=j[j.config_id==a];e=q[q.t<2];y=(e[Y+'_m']-e[Y+'_p']).abs();l=q[q.t>=2];v=(l[NR+'_m']-l[NR+'_p']).abs();s=g[(g.config_id==a)&(g.t>=2)].pivot(index=['stream','history','t'],columns='seed',values=NR)
    R['agreement'].append([100*(y>1e-12).mean(),(y*e.n_reviewed_m).max(),v.mean(),v.max(),np.mean([(s[u]-s[w]).abs().mean() for u,w in itertools.combinations(s.columns,2)])])
sg=pd.read_csv(P/'06_Post_Hoc_Replay_Results/daily_records_organization_subgroups.csv.gz').groupby(['history','config_id','group'])[['raw_recall','AUROC']].mean()
R['subgroup']=[[sg.loc[(h,a,q),k] for k in ('raw_recall','AUROC') for q in ('seen_initial_history','unseen_initial_history')] for h in HI for a in (F0,F2,FR,DE,AD)]
if __name__=='__main__':
    output=P/'generated'/'verification';output.mkdir(parents=True,exist_ok=True)
    rep=pd.read_csv(H/'reported_values.csv',dtype={'printed':str});out=[]
    for r in rep.itertuples():
        v=float(R[r.table][r.row][r.column]);s=r.printed;dec=len(s.split('.')[1]) if '.' in s else 0
        ok=v<1e-4 if s.startswith('<') else abs(v-float(s))<=.5*10**-dec+1e-9
        out.append((r.manuscript_table,r.table,r.row_label,r.column,s,f'{v:.8g}','agree' if ok else 'DIFFERS'))
    o=pd.DataFrame(out,columns=['manuscript_table','table_id','row','column','printed','recomputed','result']);o.to_csv(output/'Verification_Results.csv',index=False)
    b=o.groupby('manuscript_table').result.agg(values='size',agree=lambda s:(s=='agree').sum());t=f'Values compared: {len(o)}\nAgree at printed precision: {(o.result=="agree").sum()}\nDiffer: {(o.result!="agree").sum()}\n\n{b.to_string()}\n'
    (output/'Verification_Summary.txt').write_text(t,encoding='utf-8');print(t);sys.exit(int((o.result!='agree').any()))
