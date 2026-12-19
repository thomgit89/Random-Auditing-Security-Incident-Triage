from figstyle import *
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm,Normalize
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
BL=LinearSegmentedColormap.from_list('b',['#F3F8FD','#A9C8E6','#4C8CC4','#0D2F5C']);OR=LinearSegmentedColormap.from_list('o',['#FFF9EF','#F7CF8B','#DE8B1B','#7A3E00'])
DV=LinearSegmentedColormap.from_list('d',['#1F6FB2','#A9C8E6','#F1F2F4','#F4B59C','#D9480F'])
ST=['S0','S1','S2','S3','S4']

CV=LinearSegmentedColormap.from_list('c',[(0,'#D9480F'),(.25,'#F4B59C'),(.5,'#F4F5F7'),(1,'#6FA6D6')])
def heat(ax,M,cm,norm,fmt,rows,cols,flag=None,fs=7,rg=None,cg=None):
    """Cells with printed values; rg and cg are the row and column before which a gap separates groups."""
    M=np.asarray(M,float);n,m=M.shape;Y=np.arange(n)+(.14*(np.arange(n)>=rg) if rg else 0);X=np.arange(m)+(.14*(np.arange(m)>=cg) if cg else 0)
    for i in range(n):
        for j in range(m):
            q=cm(norm(M[i,j]));f=flag is not None and flag[i][j]
            ax.add_patch(Rectangle((X[j]+.03,Y[i]+.04),.94,.92,fc=q,ec='none'));ax.text(X[j]+.5,Y[i]+.52,fmt(M[i,j]),ha='center',va='center_baseline',fontsize=fs,color=ink(q))
            if f: ax.add_patch(Rectangle((X[j]+.05,Y[i]+.06),.90,.88,fc='none',ec=INK,lw=1.2,zorder=5))
    ax.set_xlim(0,X[-1]+1);ax.set_ylim(Y[-1]+1,0);ax.set_xticks(X+.5,cols);ax.set_yticks(Y+.5,rows);ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
def zero(ax,v=True): (ax.axvline if v else ax.axhline)(0,color='#5B6675',lw=.8,zorder=1)
def eb(ax,m,lo,hi,y,c,mk='o',ms=4,lw=1.3,mfc=None,z=4): ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=mk,color=c,ms=ms,lw=lw,capsize=2.2,capthick=1,mfc=mfc or c,mec=c,zorder=z)
def diffs(s): return [float(v.split(':')[1]) for v in s.split(';')]
def lg(fig,h,**k): fig.legend(handles=h,**{**dict(loc='upper center',ncol=len(h),columnspacing=1.4,handletextpad=.5,handlelength=1.6,bbox_to_anchor=(.5,1.005)),**k})._mid=True
def hl(m,c,l,ls='none',**k): return Line2D([],[],marker=m,color=c,ls=ls,label=l,ms=k.pop('ms',4.6),**k)

def landscape():
    c=rd('stream_day_counts');g=['dev','0','1','2','3','4'];R=['Dev.']+ST;N=c.pivot(index='group',columns='t',values='incidents').loc[g];P=c.pivot(index='group',columns='t',values='prevalence').loc[g];K=(c.assign(f=c.positives<c.cutoff)).pivot(index='group',columns='t',values='f').loc[g]
    fig,ax=plt.subplots(2,1,figsize=(W,3.5));D=[str(i) for i in range(4,17)];wk=['Tu','We','Th','Fr','Sa','Su','Mo']
    heat(ax[0],N/1000,BL,Normalize(0,23),lambda v:f'{v:.1f}',R,['']*13,rg=1);heat(ax[1],100*P,OR,Normalize(0,60),lambda v:f'{v:.0f}',R,[f'{d}\n{wk[i%7]}' for i,d in enumerate(D)],flag=K.to_numpy(),rg=1)
    ax[0].set_title('a   Incidents per day (thousands)');ax[1].set_title('b   Positive incidents (% of the day)');ax[1].set_xlabel('June 2024')
    ax[1].text(1,1.05,'Outlined: fewer positives than ranking positions',transform=ax[1].transAxes,ha='right',va='bottom',fontsize=7,color=MUTE)
    fig.tight_layout(h_pad=.9);save(fig,'data_landscape')

def development():
    l=rd('learning_curve');p=rd('development_policies');fig,ax=plt.subplots(1,2,figsize=(W,2.75),gridspec_kw=dict(width_ratios=[1,1.18]))
    a=ax[0];m=l.groupby('ladder_n').mean_auroc.mean();a.plot(m.index,m,color='#1F6FB2',lw=1.8,zorder=3);a.scatter(m.index,m,s=34,color='#1F6FB2',zorder=4,label='Mean of draws');a.scatter(l.ladder_n,l.mean_auroc,s=11,fc='white',ec='#12406B',lw=.8,zorder=5,label='One random draw')
    a.set_xscale('log');a.set_xticks([100,250,500,1000,2000,3747,74958],['100','250','500','1,000','2,000','3,747','74,958'],rotation=60,ha='right',rotation_mode='anchor',fontsize=7);a.minorticks_off();a.set_ylim(.5,.85);a.set_xlim(75,130000);a.set_xlabel('Training incidents (log scale)');a.set_ylabel('Development AUROC');a.set_title('a   Starting quality');a.grid(axis='y');a.legend(loc='lower right')
    a=ax[1];f=p[p.pareto_nondominated].sort_values('mean_yield');a.plot(f.mean_yield,f.J,color='#8A94A3',lw=1.1,ls=(0,(3,2)),zorder=2)
    for fam,c,mk in [('decay',COL[DE],'s'),('adaptive',COL[AD],'D')]: q=p[p.family==fam];a.scatter(q.mean_yield,q.J,s=13,marker=mk,fc=c,ec='none',alpha=.38,zorder=3)
    for k in ['fixed_000','fixed_010','fixed_020','fixed_040','fixed_100']: q=p[p.config_id==k].iloc[0];a.scatter(q.mean_yield,q.J,s=34,color=COL[k],marker=MK[k],zorder=4)
    for k in ['fixed_100',DE,AD]: q=p[p.config_id==k].iloc[0];a.scatter(q.mean_yield,q.J,s=62,marker=MK[k],fc=COL[k],ec=INK,lw=1.1,zorder=6)
    T={'fixed_000':('0%',6,-1,'left','center'),'fixed_010':('10%',6,4,'left','center'),'fixed_020':('20%',-17,0,'right','center'),'fixed_040':('40%',-6,-3,'right','center'),'fixed_100':('Fully random\n(selected)',0,-16,'center','center')}
    for k,(t,dx,dy,ha,va) in T.items(): q=p[p.config_id==k].iloc[0];a.annotate(t,(q.mean_yield,q.J),xytext=(dx,dy),textcoords='offset points',fontsize=7,ha=ha,va=va,linespacing=1.1,zorder=8,path_effects=[pe.withStroke(linewidth=1,foreground='white')])
    q=p[p.config_id==AD].iloc[0];a.annotate('Adaptive (selected)',(q.mean_yield,q.J),xytext=(-8,9),textcoords='offset points',fontsize=7,ha='right',color=COL[AD],fontweight='bold');q=p[p.config_id==DE].iloc[0];a.annotate('Decay (selected)',(q.mean_yield,q.J),xytext=(6,8),textcoords='offset points',fontsize=7,color='#9A5C00',fontweight='bold')
    a.set_xlim(.12,.56);a.set_ylim(.4745,.4985);a.set_xlabel('Development detection yield');a.set_ylabel('Objective $J$ (mean normalized recall)');a.set_title('b   Policy search: 101 configurations');a.grid()
    a.legend(handles=[hl('o','#3F7FBA','Fixed share'),hl('s',COL[DE],'Decay'),hl('D',COL[AD],'Adaptive'),Line2D([],[],color='#8A94A3',ls=(0,(3,2)),lw=1.1,label='Nondominated')],loc='lower left',handletextpad=.4,borderaxespad=.2)
    fig.tight_layout(w_pad=1.6);save(fig,'development_results')

def primary():
    p=rd('primary');fig,ax=plt.subplots(1,3,figsize=(W,2.7),gridspec_kw=dict(width_ratios=[1,1,.92]));Y={'pooled':0,'short':1,'expanded':2};CC={'pooled':INK,'short':HC['short'],'expanded':HC['expanded']}
    for a,k,t in [(ax[0],'P1','a   P1: adaptive '+MN+' fully random'),(ax[1],'P2','b   P2: adaptive '+MN+' decay')]:
        zero(a)
        for h,y in Y.items():
            q=p[(p.contrast==k)&(p.history==h)].sort_values('stream')
            if h=='pooled': a.axhspan(-.5,.5,color='#F3F5F8',zorder=0)
            eb(a,q['mean'].iloc[0],q.low.iloc[0],q.high.iloc[0],y+.17,CC[h],'D',4.8,1.6)
            a.scatter(q['diff'],[y-.17]*5,s=15,fc='white',ec=CC[h],lw=1,zorder=4)
        a.set_yticks([0,1,2],['Pooled\n(primary)','Short','Expanded'] if k=='P1' else ['']*3);a.set_ylim(2.5,-.5);a.set_title(t);a.set_xlabel('Difference in NR@10%');a.grid(axis='x')
        if k=='P2':a.tick_params(axis='y',length=0)
    ax[0].axvline(-.01,color='#C2255C',lw=1.1,ls=(0,(4,2)));ax[0].text(-.0118,2.46,'margin '+MN+'0.010',color='#C2255C',fontsize=6.8,ha='right',va='bottom')
    for a in ax[:2]: a.set_xlim(-.053,.039);a.set_xticks([-.04,-.02,0,.02])
    a=ax[2];z=rd('precision');f=rd('feasibility').set_index('streams');z=z[z.hypothetical_streams<=30];a.plot(z.hypothetical_streams,z.expected_half_width,color='#1F6FB2',lw=1.6,zorder=3)
    for r in z.itertuples():
        n=r.hypothetical_streams;ok=n in f.index and f.streams_dominated[n]==0;bad=n in f.index and f.streams_dominated[n]>0
        a.scatter(n,r.expected_half_width,s=26,fc='#1F6FB2' if ok else 'white',ec='#D9480F' if bad else '#1F6FB2',marker='X' if bad else 'o',lw=1.1,zorder=5)
    a.axhline(.01,color='#C2255C',lw=1.1,ls=(0,(4,2)));a.text(31.6,.0103,'margin',color='#C2255C',fontsize=6.8,ha='right',va='bottom');a.annotate('this study',(5,z.expected_half_width.iloc[0]),xytext=(7,0),textcoords='offset points',fontsize=7,va='center');a.set_xlim(3,32);a.set_ylim(0,.021);a.set_xlabel('Number of streams');a.set_ylabel('CI half-width of P1');a.set_title('c   Precision of P1');a.grid(axis='y')
    a.legend(handles=[hl('o','#1F6FB2','Feasible'),hl('X','#D9480F','Not feasible',mfc='white'),hl('o','#1F6FB2','Not evaluated',mfc='white')],loc='lower left',fontsize=6.8,handletextpad=.2,borderaxespad=.1,labelspacing=.25)
    ax[2].set_yticks([0,.005,.01,.015,.02],['0','0.005','0.010','0.015','0.020']);fig.tight_layout(w_pad=1.0);P=[a.get_position() for a in ax];l,e=P[0].x0,P[2].x0-.10;w=(e-l-.035)/2
    ax[0].set_position([l,P[0].y0,w,P[0].height]);ax[1].set_position([e-w,P[1].y0,w,P[1].height]);save(fig,'primary_results')
MP=['fixed_010','fixed_020','fixed_040',AD]

def monitoring_scatter():
    d=rd('monitoring_points');pl=rd('monitoring_pooled').set_index('config_id');e=rd('e0').set_index('config_id');fig,ax=plt.subplots(1,4,figsize=(W,2.55),sharey=True)
    for a,k in zip(ax,MP):
        q=d[d.config_id==k];a.plot([0,1],[0,1],color=INK,lw=.9,zorder=4);a.scatter(q['T_last'],q.E0,s=3.5,color=E0C,alpha=.28,lw=0,rasterized=True,zorder=3);a.scatter(q['T_last'],q.E2,s=3.5,color=E2C,alpha=.28,lw=0,rasterized=True,zorder=3)
        a.set_xlim(0,.58);a.set_ylim(0,1.02);a.set_xticks([0,.2,.4]);a.set_yticks([0,.2,.4,.6,.8,1]);a.set_title(NM[k]+(' audit' if 'fixed' in k else ''),loc='center',pad=15);a.grid()
        a.text(.5,1.045,f'E0 {e.E0_bias[k]:+.3f}     '.replace('-',MN),color='#B23A0B',fontsize=7,ha='right',va='bottom',transform=a.transAxes,fontweight='bold');a.text(.5,1.045,f'    E2 {pl.bias[k]:+.3f}'.replace('-',MN),color='#1A5C94',fontsize=7,ha='left',va='bottom',transform=a.transAxes,fontweight='bold')
    ax[0].set_ylabel('Estimated recall');fig.supxlabel('True raw recall of the released cohort, $T_{\\mathrm{last}}$',fontsize=8,y=.018)
    lg(fig,[hl('o',E0C,'E0, reviewed only'),hl('o',E2C,'E2, audit weighted'),Line2D([],[],color=INK,lw=.9,label='Perfect estimate')]);fig.tight_layout(rect=(0,0,1,.93),w_pad=.5);save(fig,'monitoring_truth')

def monitoring_heat():
    s=rd('monitoring_by_stream');p=rd('monitoring_pooled').set_index('config_id');fig,ax=plt.subplots(1,3,figsize=(W,2.0),gridspec_kw=dict(width_ratios=[1.13,1,1]))
    def M(v): return np.c_[s.pivot(index='config_id',columns='stream',values=v).loc[MP].to_numpy(),p.loc[MP,v]]
    f=lambda v,d=3:f'{v:+.3f}'.replace('-',MN) if abs(v)>=.0005 else '0.000';rows=[NM[k] for k in MP];cols=ST+['All'];b,c=M('bias'),M('coverage')
    heat(ax[0],b,DV,TwoSlopeNorm(0,-.025,.025),f,rows,cols,np.abs(b)>.02,6.3,cg=5);heat(ax[1],c,CV,TwoSlopeNorm(.90,.76,1.0),lambda v:f'{v:.3f}',['']*4,cols,c<.80,6.3,cg=5);heat(ax[2],M('current_MAE'),OR,Normalize(.03,.16),lambda v:f'{v:.3f}',['']*4,cols,None,6.3,cg=5)
    for a,t in zip(ax,['a   E2 bias','b   Coverage (nominal 0.90)','c   Error against current day']): a.set_title(t);a.set_xlabel('Evaluation stream')
    fig.tight_layout(w_pad=.35,pad=.2);save(fig,'monitoring_streams',small=6.2)

def interval():
    ic=rd('interval_comparison');b=ic[(ic.scenario=='baseline_replay')&ic.exact_coverage.notna()];A,X='#1F6FB2','#C77700';fig,ax=plt.subplots(1,2,figsize=(W,2.55))
    for j,k in enumerate(MP):
        q=b[b.config_id==k]
        for u,c,mk,o in [('analytic',A,'o',-.17),('exact',X,'D',.17)]:
            for a,v in zip(ax,['coverage','width']): y=q[f'{u}_{v}'];w=.08 if a is ax[0] and u=='exact' else .11;a.plot([j+o-w,j+o+w],[y.mean()]*2,color=c,lw=2.6,zorder=3,solid_capstyle='butt');a.scatter(np.linspace(j+o-.07,j+o+.07,5),y,s=17,marker=mk,fc='white',ec=c,lw=1,zorder=4)
    ax[0].axhline(.9,color=INK,ls=(0,(4,2)),lw=.9);ax[0].text(-.46,.9035,'Nominal level',fontsize=7,va='bottom');ax[0].set_ylim(.76,1.015);ax[0].set_ylabel('Empirical coverage');ax[1].set_ylabel('Mean width (recall units)');ax[1].set_ylim(0,.6);ax[0].set_title('a   Coverage');ax[1].set_title('b   Width')
    for a in ax: a.set_xticks(range(4),[NM[k] for k in MP]);a.set_xlim(-.5,3.5);a.grid(axis='y')
    lg(fig,[hl('o',A,'Analytic (delta method)',mfc='white'),hl('D',X,'Conservative hypergeometric',mfc='white'),Line2D([],[],color=MUTE,lw=2.6,label='Five-stream mean')]);fig.tight_layout(rect=(0,0,1,.93),w_pad=1.5);save(fig,'interval_calibration')

def interval_example():
    d=rd('interval_example');fig,ax=plt.subplots(1,5,figsize=(W,2.4),sharey=True)
    for i,a in enumerate(ax):
        q=d[d.stream==i].sort_values('t');r=q[q.t>=2];x=r.t+1
        a.fill_between(x,r.E2_exact_low,r.E2_exact_high,color='#F7DFB4',lw=0);a.fill_between(x,r.E2_analytic_low,r.E2_analytic_high,color='#9CC3E6',lw=0);a.plot(x,r.E2,color=E2C,lw=1.2,marker='o',ms=2.4);a.plot(x,r['T_last'],color=INK,lw=1.3);a.plot(x,r[RR],color='#C2255C',lw=1.1,ls=(0,(3,1.6)))
        a.set_title(f'Stream {i}',loc='center');a.set_xticks([4,8,12]);a.set_xlim(2.6,13.4);a.set_ylim(0,.95);a.grid(axis='y')
    ax[0].set_ylabel('Raw recall@10%');fig.supxlabel('Replay day',fontsize=8,y=.018)
    lg(fig,[Line2D([],[],color=INK,lw=1.3,label='True recall, released cohort'),Line2D([],[],color=E2C,lw=1.2,marker='o',ms=2.8,label='E2'),Rectangle((0,0),1,1,fc='#9CC3E6',label='Analytic 90%'),Rectangle((0,0),1,1,fc='#F7DFB4',label='Conservative 90%'),Line2D([],[],color='#C2255C',lw=1.1,ls=(0,(3,1.6)),label='True recall, current day')],columnspacing=1.1);fig.tight_layout(rect=(0,0,1,.92),w_pad=.4);save(fig,'interval_example')
CL={'SGD_original':'SGD (primary)','SGD_regularized':'Regularized SGD','MultinomialNB':'Multinomial NB'}

def updating():
    u=rd('updating');p=rd('paired_policy_contrasts');p=p[p.classifier.notna()];fig,ax=plt.subplots(1,3,figsize=(W,3.05),gridspec_kw=dict(width_ratios=[1.25,1,1]),sharey=False);Y=[];L=[];y=0
    for h in ['short','expanded']:
        for c in CL:
            Y.append(y);L.append(CL[c]);
            for k,o,mf in [('C1',-.17,'white'),('C4',.17,None)]:
                q=u[(u.classifier==c)&(u.history==h)&(u.contrast==k)];eb(ax[0],q['mean'].iloc[0],q.low.iloc[0],q.high.iloc[0],y+o,HC[h],HM[h],4.1,1.3,mfc=mf)
            for a,m in [(ax[1],NR),(ax[2],'AUROC')]:
                r=p[(p.classifier==c)&(p.history==h)&(p.metric==m)].iloc[0];eb(a,r['mean'],r.low,r.high,y,HC[h],HM[h],4.1,1.3);a.scatter(diffs(r.stream_differences),[y+.28]*5,s=7,color=HC[h],alpha=.55,lw=0)
            y+=1
        y+=.45
    for a,t in zip(ax,['a   Updated '+MN+' frozen (NR)','b   Random '+MN+' priority (NR)','c   Random '+MN+' priority (AUROC)']):
        zero(a);a.set_title(t);a.grid(axis='x');a.set_ylim(y-.75,-.6);a.axhline(2.72,color='#C9D1DB',lw=.7);a.set_yticks(Y,L if a is ax[0] else ['']*6)
        if a is not ax[0]: a.tick_params(axis='y',length=0)
    ax[1].set_xlim(-.14,.34);ax[2].set_xlim(-.06,.31);fig.supxlabel('Paired difference (five-stream mean, 95% interval)',fontsize=8,y=.018)
    lg(fig,[hl('o',HC['short'],'Short history'),hl('D',HC['expanded'],'Expanded history'),hl('s',MUTE,'C1: priority review',mfc='white'),hl('s',MUTE,'C4: random review'),hl('.',MUTE,'One stream',ms=4)],columnspacing=1.1);fig.tight_layout(rect=(0,0,1,.94),w_pad=.6);save(fig,'updating_effects')

def frontier():
    f=rd('frontier');fig,ax=plt.subplots(2,3,figsize=(W,3.75),sharex=True,sharey='row')
    for j,c in enumerate(CL):
        for i,(m,yl) in enumerate([(NR,'Normalized recall@10%'),('AUROC','AUROC')]):
            a=ax[i,j];q=f[f.classifier==c].set_index('config_id');z=q.loc[POL[:5]];a.plot(z.yield_immediate,z[m],color='#B9C6D6',lw=1.2,zorder=2)
            for k in POL: a.scatter(q.yield_immediate[k],q[m][k],s={DE:56,AD:44,'fixed_000':40,'fixed_100':40}.get(k,30),marker=MK[k],color=COL[k],ec='white',lw=.7,zorder={DE:4,AD:6}.get(k,5))
            a.grid();a.set_xlim(.18,.73)
            if i==0:a.set_title(CL[c],loc='center')
            if j==0:a.set_ylabel(yl)
    ax[0,0].set_ylim(.53,.70);ax[1,0].set_ylim(.665,.815);fig.supxlabel('Immediate detection yield (positives per reviewed incident)',fontsize=8,y=.018)
    lg(fig,[hl(MK[k],COL[k],{'fixed_000':'0%','fixed_010':'10%','fixed_020':'20%','fixed_040':'40%','fixed_100':'100% (random)'}.get(k,NM[k]),ls='none') for k in POL],columnspacing=1.3,handletextpad=.2);fig.tight_layout(rect=(0,0,1,.95),w_pad=.7,h_pad=.8);save(fig,'ranking_detection')

def paired():
    p=rd('paired_policy_contrasts');p=p[p.classifier.isna()];o=['fixed_000','fixed_010','fixed_020','fixed_040','fixed_100',DE];fig,ax=plt.subplots(1,4,figsize=(W,2.55),sharey=True)
    for a,(m,t) in zip(ax,[(NR,'a   NR@10%'),(RR,'b   Raw recall@10%'),('AUROC','c   AUROC'),('yield_immediate','d   Detection yield')]):
        zero(a)
        for i,k in enumerate(o): r=p[(p.second==k)&(p.metric==m)].iloc[0];eb(a,r['mean'],r.low,r.high,i-.13,COL[k],MK[k],4,1.3);a.scatter(diffs(r.stream_differences),[i+.22]*5,s=7,color=COL[k],alpha=.6,lw=0)
        a.set_title(t);a.grid(axis='x');a.set_ylim(5.6,-.6)
    ax[0].set_yticks(range(6),['vs. priority only','vs. fixed 10%','vs. fixed 20%','vs. fixed 40%','vs. fully random','vs. decay']);ax[0].set_xticks([0,.05,.1]);ax[2].set_xticks([0,.05,.1]);ax[1].set_xticks([0,.05]);fig.supxlabel('Adaptive minus comparator',fontsize=8,y=.018);lg(fig,[Line2D([],[],marker='o',color=MUTE,lw=1.3,ms=4,label='Five-stream mean and 95% interval'),hl('.',MUTE,'One stream',ms=4.5)]);fig.tight_layout(rect=(0,0,1,.93),w_pad=.7);save(fig,'paired_comparisons')

def trajectories():
    d=rd('trajectories');ks=['fixed_000','fixed_020','fixed_100',DE,AD];fig,ax=plt.subplots(3,2,figsize=(W,4.7),sharex=True,sharey='row')
    for j,h in enumerate(['short','expanded']):
        for i,(m,yl) in enumerate([('share','Audit share'),(NR,'Normalized recall@10%'),('AUROC','AUROC')]):
            a=ax[i,j];a.axvspan(.5,2.5,color='#EEF1F5',lw=0,zorder=0)
            for k in ks: q=d[(d.history==h)&(d.config_id==k)].sort_values('t');a.plot(q.t+1,q[m],color=COL[k],lw=2 if k==AD else 1.4,marker=MK[k],ms=3.6 if MK[k] in'^v' else 2.8,zorder=5 if k==AD else 4,mec='white',mew=.2 if MK[k] in'^v' else .3)
            a.grid(axis='y');a.set_xlim(.5,13.5);a.set_xticks([1,3,5,7,9,11,13])
            if i==0:a.set_title(HN[h],loc='center');a.text(1.5,.72,'no labels\nreleased',fontsize=6.5,color=MUTE,ha='center',va='center',linespacing=1.1)
            if j==0:a.set_ylabel(yl)
            if i==2:a.set_xlabel('Replay day (1 = 4 June 2024)')
    fig.align_ylabels();lg(fig,[hl(MK[k],COL[k],NM[k],ls='-',ms=3.6,lw=1.6) for k in ks],columnspacing=1.2);fig.tight_layout(rect=(0,0,1,.955),h_pad=.7,w_pad=.9);save(fig,'daily_trajectories')

def drift():
    f=rd('frozen_auroc');g=rd('drift_indicator').set_index(['stream','history']);d=rd('drift_contrasts');fig=plt.figure(figsize=(W,4.5));gs=fig.add_gridspec(2,1,height_ratios=[1,1.05],hspace=.72,left=.085,right=.985,top=.865,bottom=.095);g1=gs[0].subgridspec(1,5,wspace=.12);A=None
    for s in range(5):
        a=fig.add_subplot(g1[s],sharey=A);A=A or a;a.axvspan(.6,4.4,color='#EEF1F5',lw=0);a.axvspan(9.6,13.4,color='#EEF1F5',lw=0)
        for h in HC:
            q=f[(f.stream==s)&(f.history==h)].sort_values('t');a.plot(q.t+1,q.AUROC,color=HC[h],lw=1.5,marker=HM[h],ms=2.4)
            v,dr=g.change[(s,h)],g.drift[(s,h)];a.text(.49 if h=='short' else .53,1.035,f'{v:+.3f}'.replace('-',MN)+('*' if dr else ''),transform=a.transAxes,fontsize=6.8,color=HC[h],ha='right' if h=='short' else 'left',va='bottom',fontweight='bold')
        a.set_title(f'Stream {s}',loc='center',pad=15);a.set_xticks([1,7,13]);a.set_ylim(.2,1.0);a.set_xlim(.3,13.7);a.grid(axis='y')
        if s: a.tick_params(labelleft=False)
        else:a.set_ylabel('AUROC, frozen model')
        if s==2:a.set_xlabel('Replay day')
    fig.text(.012,.975,'a   Drift of the starting model',fontsize=8.2,fontweight='bold',va='top');fig.text(.012,.478,'b   Policy contrasts, early (days 1–6) and late (days 7–13)',fontsize=8.2,fontweight='bold',va='top')
    fig.legend(handles=[hl('o',HC['short'],'Short history',ls='-',lw=1.5,ms=3.4),hl('D',HC['expanded'],'Expanded history',ls='-',lw=1.5,ms=3.4)],loc='upper right',ncol=2,bbox_to_anchor=(.99,.995))
    g2=gs[1].subgridspec(1,2,wspace=.08);L=['vs. decay, early','vs. decay, late','vs. random, early','vs. random, late']
    for j,(m,t) in enumerate([(NR,'Normalized recall@10%'),('AUROC','AUROC')]):
        a=fig.add_subplot(g2[j]);zero(a);i=0
        for b in [DE,'fixed_100']:
            for pr in ['early','late']:
                for sc,o,mf in [('all',-.15,None),('drift_present',.17,'white')]: r=d[(d.metric==m)&(d.second==b)&(d.period==pr)&(d['scope']==sc)].iloc[0];eb(a,r['mean'],r.low,r.high,i+o,COL[b],MK[b],4.2,1.3,mfc=mf)
                i+=1
        a.set_ylim(3.5,-.5);a.set_yticks(range(4),L if j==0 else ['']*4);a.set_title(t,loc='center',fontsize=8,fontweight='normal');a.grid(axis='x');a.axhline(1.5,color='#C9D1DB',lw=.7);a.set_xlabel('Adaptive minus comparator')
        if j:a.tick_params(axis='y',length=0)
        else:a.set_position([.165,a.get_position().y0,.395,a.get_position().height])
        if j:a.set_position([.59,a.get_position().y0,.395,a.get_position().height])
    fig.legend(handles=[hl('o',MUTE,'All cells'),hl('o',MUTE,'Drift cells (3 streams)',mfc='white')],loc='upper right',ncol=2,bbox_to_anchor=(.99,.4955),handletextpad=.3)
    save(fig,'drift_analysis')
SC=[('baseline_replay','Baseline (8%, 2 days)'),('budget04_delay2','Budget 4%'),('budget12_delay2','Budget 12%'),('budget08_delay1','Delay 1 day'),('budget08_delay4','Delay 4 days'),('ablation_no_entity_role','No EntityType, EvidenceRole'),('ablation_detector_category','DetectorId, Category only'),('exclude_preliminary','Preliminary sample removed'),('controlled_half_expanded','Half of expanded history')]

def forest():
    pc=rd('paired_contrasts');fig,ax=plt.subplots(1,3,figsize=(W,3.95),sharey=True)
    for a,(b,t) in zip(ax,[('fixed_100','a   '+MN+' fully random'),(DE,'b   '+MN+' decay'),('fixed_040','c   '+MN+' fixed 40%')]):
        zero(a)
        for i,(s,n) in enumerate(SC):
            if i%2==0:a.axhspan(i-.5,i+.5,color='#F5F7FA',lw=0,zorder=0)
            for h,o in [('short',-.18),('expanded',.18)]:
                q=pc[(pc.scenario==s)&(pc.history==h)&(pc.second==b)&(pc.metric==NR)]
                if len(q): r=q.iloc[0];eb(a,r['mean'],r.low,r.high,i+(o if s!='controlled_half_expanded' else 0),HC[h],HM[h],3.9,1.3)
        a.set_title(t.split('   ')[0]+'   Adaptive '+t.split('   ')[1]);a.set_xlim(-.061,.061);a.set_xticks([-.04,0,.04]);a.grid(axis='x');a.set_ylim(8.5,-.5)
    ax[0].axvline(-.01,color='#C2255C',ls=(0,(4,2)),lw=1);ax[0].set_yticks(range(9),[n for _,n in SC]);fig.supxlabel('Difference in normalized recall@10% (five-stream mean, 95% interval)',fontsize=8,y=.018)
    lg(fig,[hl('o',HC['short'],'Short history',ls='-',lw=1.3),hl('D',HC['expanded'],'Expanded history',ls='-',lw=1.3),Line2D([],[],color='#C2255C',ls=(0,(4,2)),lw=1,label='P1 margin, for orientation')]);fig.tight_layout(rect=(0,0,1,.955),w_pad=.6);save(fig,'sensitivity_forest')

def response():
    p=rd('policy_summary').set_index(['scenario','history','config_id']);ks=['fixed_000','fixed_020','fixed_040','fixed_100',DE,AD];fig,ax=plt.subplots(2,4,figsize=(W,3.5),sharey='row')
    for j,(v,h) in enumerate([('b','short'),('b','expanded'),('d','short'),('d','expanded')]):
        S=[(4,'budget04_delay2'),(8,'baseline_replay'),(12,'budget12_delay2')] if v=='b' else [(1,'budget08_delay1'),(2,'baseline_replay'),(4,'budget08_delay4')]
        for i,m in enumerate([NR,'yield_immediate']):
            a=ax[i,j]
            for k in ks:c=COL[k];a.plot([x for x,_ in S],[p[m][(s,h,k)] for _,s in S],color=c,lw=2 if k==AD else 1.3,marker=MK[k],ms=4.6 if MK[k] in'^v' else 3.8,mec='white',mew=.3,zorder=5 if k==AD else 3)
            a.set_xticks([x for x,_ in S],[f'{x}%' if v=='b' else str(x) for x,_ in S]);a.margins(x=.12);a.grid(axis='y')
            if i==0:a.set_title(HN[h],loc='center')
            else:a.set_xlabel('Review budget' if v=='b' else 'Label delay (days)')
    ax[0,0].set_ylabel('Normalized recall@10%');ax[1,0].set_ylabel('Detection yield');fig.align_ylabels()
    lg(fig,[hl(MK[k],COL[k],{'fixed_000':'Priority only','fixed_100':'Fully random'}.get(k,NM[k]),ls='-',lw=1.5,ms=4) for k in ks],columnspacing=1.1,handlelength=1.4);fig.tight_layout(rect=(0,0,1,.945),w_pad=.5,h_pad=.7)
    for r in ax:
        for a,dx in zip(r,[0,-.006,.006,0]): p_=a.get_position();a.set_position([p_.x0+dx,p_.y0,p_.width,p_.height])
    save(fig,'budget_delay_response')

def subgroups():
    g=rd('organization_subgroups_summary').set_index(['history','config_id','group']);ks=POL;fig,ax=plt.subplots(1,4,figsize=(W,2.75),sharey=True);cs={'seen_initial_history':'#1D5A9E','unseen_initial_history':'#C77700'}
    for j,(m,h) in enumerate([('mean_daily_recall','short'),('mean_daily_recall','expanded'),('AUROC','short'),('AUROC','expanded')]):
        a=ax[j]
        for i,k in enumerate(ks):
            v=[g[m][(h,k,q)] for q in cs];a.plot(v,[i,i],color='#C9D1DB',lw=2.2,zorder=2,solid_capstyle='round')
            for q,mk,x in zip(cs,'oD',v):a.scatter(x,i,s=26,marker=mk,color=cs[q],zorder=4,ec='white',lw=.5)
        a.set_title(('a   ' if j==0 else 'b   ' if j==1 else 'c   ' if j==2 else 'd   ')+HN[h]);a.set_xlabel('Raw recall@10%' if j<2 else 'AUROC');a.grid(axis='x');a.set_xlim((.14,.38) if j<2 else (.53,.87));a.set_ylim(6.6,-.6);a.axhline(4.5,color='#C9D1DB',lw=.7,ls=(0,(3,2)))
    ax[0].set_yticks(range(7),[NM[k].replace(' (0%)','').replace(' (100%)','') for k in ks]);lg(fig,[hl('o',cs['seen_initial_history'],'Organizations seen in training'),hl('D',cs['unseen_initial_history'],'Organizations not seen in training')]);fig.tight_layout(rect=(0,0,1,.94),w_pad=.6);save(fig,'organization_subgroups')

def constant():
    s=rd('share_paths');p=rd('paired_contrasts');fig,ax=plt.subplots(1,2,figsize=(W,2.65),gridspec_kw=dict(width_ratios=[1.05,1]));a=ax[0]
    for h in HC: q=s[(s.history==h)&(s.config_id==AD)].sort_values('t');a.fill_between(q.t+1,q['min'],q['max'],color=HC[h],alpha=.14,lw=0);a.plot(q.t+1,q['mean'],color=HC[h],lw=1.9,marker=HM[h],ms=3.2)
    a.axhline(.2801617,color=MUTE,lw=1.5);q=s[(s.history=='short')&(s.config_id==DE)].sort_values('t');a.plot(q.t+1,q['mean'],color=COL[DE],lw=1.4,ls=(0,(4,2)));a.set_ylim(0,.54);a.set_xlim(.6,13.4);a.set_xticks([1,4,7,10,13]);a.set_xlabel('Replay day');a.set_ylabel('Audit share');a.set_title('a   Realized audit share');a.grid(axis='y')
    lg(fig,[hl('o',HC['short'],'Adaptive, short history',ls='-',lw=1.7,ms=3.6),hl('D',HC['expanded'],'Adaptive, expanded history',ls='-',lw=1.7,ms=3.4),Line2D([],[],color=MUTE,lw=1.5,label='Constant 28.0%'),Line2D([],[],color=COL[DE],lw=1.4,ls=(0,(4,2)),label='Decay schedule')])
    a=ax[1];zero(a)
    for i,(m,n) in enumerate([(NR,'NR@10%'),(RR,'Raw recall'),('AUROC','AUROC'),('AP','Avg. precision'),('yield_immediate','Yield')]):
        for h,o in [('short',-.17),('expanded',.17)]: r=p[(p.scenario=='baseline_replay')&(p.history==h)&(p.second=='fixed_dev_share')&(p.metric==m)].iloc[0];eb(a,r['mean'],r.low,r.high,i+o,HC[h],HM[h],4.1,1.3)
    a.set_yticks(range(5),['NR@10%','Raw recall','AUROC','Avg. precision','Yield']);a.set_ylim(4.6,-.6);a.grid(axis='x');a.set_xlabel('Adaptive minus constant 28.0% share');a.set_title('b   Paired differences');fig.tight_layout(rect=(0,0,1,.93),w_pad=1.2);save(fig,'constant_share')

def s_agree():
    d=rd('replay_agreement');fig,ax=plt.subplots(1,2,figsize=(W,2.75),gridspec_kw=dict(width_ratios=[1,1.25]));a=ax[0];a.plot([0,1],[0,1],color=INK,lw=.8,zorder=2)
    a.scatter(d[NR+'_archived'],d[NR+'_revision'],s=3,color='#1F6FB2',alpha=.25,lw=0,rasterized=True,zorder=3);a.set_xlim(.0,1);a.set_ylim(.0,1);a.set_aspect('equal');a.set_xlabel('Main evaluation, daily NR@10%');a.set_ylabel('Post hoc baseline, daily NR@10%');a.set_title('a   9,100 matched records');a.grid()
    a=ax[1];g=d.groupby(['config_id','t'])[NR+'_abs_diff'].mean()
    for k in POL: a.plot(range(1,14),g[k],color=COL[k],marker=MK[k],ms=3.2,lw=1.4,label=NM[k])
    a.set_xlabel('Replay day');a.set_ylabel('Mean absolute NR difference');a.set_title('b   Growth over the window');a.grid(axis='y');a.set_xticks([1,4,7,10,13]);a.legend(fontsize=6.5,loc='upper left',borderaxespad=.1);fig.tight_layout(w_pad=1.2);save(fig,'supp_replay_agreement')
def s_scen():
    p=rd('policy_summary');ks=['fixed_000','fixed_020','fixed_040','fixed_100',DE,AD];R=[(s,h,n) for s,n in SC for h in ['short','expanded'] if len(p[(p.scenario==s)&(p.history==h)])];fig,ax=plt.subplots(1,2,figsize=(W,4.6))
    for a,m,cm,nr,t in [(ax[0],NR,BL,Normalize(.42,.80),'a   Normalized recall@10%'),(ax[1],'yield_immediate',OR,Normalize(.15,.95),'b   Detection yield')]:
        q=p.set_index(['scenario','history','config_id'])[m];M=[[q[(s,h,k)] for k in ks] for s,h,_ in R];B=[[v==max(r) for v in r] for r in M];heat(a,M,cm,nr,lambda v:f'{v:.3f}',[f'{n}, {h[:5].rstrip("n")+("." if h!="short" else "")}' if 0 else f'{n} ({"S" if h=="short" else "E"})' for s,h,n in R] if a is ax[0] else ['']*len(R),['0%','20%','40%','100%','Decay','Adaptive'],B,7);a.set_title(t);a.tick_params(axis='y',labelsize=7);a.tick_params(axis='x',labelsize=6.9)
    fig.tight_layout(w_pad=.6,pad=.3);save(fig,'supp_scenario_means')
def s_cov():
    ic=rd('interval_comparison');ks=['fixed_020','fixed_040','fixed_100',DE,AD];g=ic.groupby(['scenario','config_id'])[['analytic_coverage','MAE']].mean();fig,ax=plt.subplots(1,2,figsize=(W,2.75))
    for a,m,cm,nr,t in [(ax[0],'analytic_coverage',CV,TwoSlopeNorm(.90,.76,1.0),'a   Coverage of the analytic interval'),(ax[1],'MAE',BL,Normalize(.01,.11),'b   Mean absolute error of E2')]:
        heat(a,[[g[m][(s,k)] for k in ks] for s,_ in SC],cm,nr,lambda v:f'{v:.3f}',[n for _,n in SC] if a is ax[0] else ['']*9,['20%','40%','100%','Decay','Adaptive'],None,7);a.set_title(t)
    fig.tight_layout(w_pad=.8);save(fig,'supp_monitoring_scenarios')
def s_half():
    c=rd('controlled_history_contrasts').query('n_streams>0');ks=['fixed_000','fixed_020','fixed_040','fixed_100',DE,AD];fig,ax=plt.subplots(1,4,figsize=(W,2.35),sharey=True)
    for a,(m,t) in zip(ax,[(NR,'a   NR@10%'),(RR,'b   Raw recall@10%'),('AUROC','c   AUROC'),('yield_immediate','d   Detection yield')]):
        zero(a)
        for i,k in enumerate(ks): r=c[(c.policy==k)&(c.metric==m)].iloc[0];eb(a,r['mean'],r.low,r.high,i-.12,COL[k],MK[k],4,1.3);a.scatter(diffs(r.stream_differences),[i+.24]*5,s=6,color=COL[k],alpha=.6,lw=0)
        a.set_title(t);a.set_xlim(-.028,.028);a.set_xticks([-.02,0,.02]);a.grid(axis='x');a.set_ylim(5.6,-.6)
    ax[0].set_yticks(range(6),[NM[k].replace(' (0%)','').replace(' (100%)','') for k in ks]);fig.supxlabel('Half minus full expanded history',fontsize=8,y=.018);lg(fig,[Line2D([],[],marker='o',color=MUTE,lw=1.3,ms=4,label='Five-stream mean and 95% interval'),hl('.',MUTE,'One stream',ms=4.5)]);fig.tight_layout(rect=(0,0,1,.93),w_pad=.7);save(fig,'supp_training_size')
MAIN=[landscape,development,primary,monitoring_scatter,monitoring_heat,interval,interval_example,updating,frontier,paired,trajectories,drift,forest,response,subgroups,constant];SUPP=[s_agree,s_scen,s_cov,s_half]
if __name__=='__main__':
    import sys
    for f in MAIN+SUPP:
        if len(sys.argv)<2 or f.__name__ in sys.argv[1:]: f()
