from figstyle import *
B_,A_,T_,V_,G_,R_='#1F6FB2','#B06500','#00807A','#6C4AB6','#5B6675','#C2255C'
LB,LA,LT,LV,LG,LR='#EAF2FB','#FDF3E1','#E3F5F3','#F0ECFA','#F3F5F8','#FCEAF0'

def study_design():
    fig,ax=canvas(3.75);x0=.90;cw=.742;y0=.46;rh=.60;split=.13
    st=['Preliminary\nstudy','Data\npreparation','Monitoring\nvalidation','Starting\nquality','Policy\nselection','Main\nevaluation','Post hoc\nanalyses']
    hc=[G_,B_,T_,T_,T_,R_,V_];top=y0+3*rh+.09;X=[x0+i*cw+(split if i>4 else 0) for i in range(7)]
    for i,(s,c) in enumerate(zip(st,hc)):
        pts=np.array([[.025,0],[cw-.095,0],[cw-.01,.27],[cw-.095,.54],[.025,.54],[.10 if i else .025,.27]])+[X[i],top];ax.add_patch(Polygon(pts,fc=c,ec='none',zorder=3))
        para(ax,X[i]+cw/2+(.02 if i else -.025),top+.27,s,6.6,'white',fw='bold',sp=1.18)
    def br(a,b,t,c):
        u,v=X[a]+.025,X[b]+cw-.025;ax.plot([u,v],[top+.64]*2,color=c,lw=1.4,solid_capstyle='butt');para(ax,(u+v)/2,top+.74,t,7,c,fw='bold')
    br(0,0,'Exploratory',G_);br(2,4,'Development stream only',T_);br(5,5,'Prespecified',R_);br(6,6,'Exploratory',V_)
    K={'perf':('#C2255C','white','Performance\ncomputed'),'grade':('#F2B8C9',INK,'Grades read,\ncounts tabulated'),'id':('#D3DDE9',INK,'Identifiers and\ntimestamps only'),'train':('#BFE3E0',INK,'Used for\ninitial training'),'no':('#F3F5F8','#5B6675','Not used')}
    rows=[('Evaluation\nstreams 0–4','529,556\nincidents',['perf:Performance\non 44,419','grade:Counts by\nstream and day','no:Not\nscored','id:IDs and\ntimestamps','id:Keys and\ntimestamps','perf:Performance\n4,200 runs','perf:Performance\n5,300 runs']),
          ('Development\nstream','97,295\nincidents',['perf:Performance\non 7,975','grade:Counts by\nstream and day','perf:Estimator\naccuracy','perf:Model\nquality','perf:101 policies\ncompared','no:Not used','no:Existing\nresults only']),
          ('Training\nhistories','74,958\nincidents',['train:Training\non 6,163','grade:Counts by\nhistory']+['train:Initial\ntraining']*5)]
    for j,(a,b,c) in enumerate(rows):
        y=y0+(2-j)*rh;para(ax,x0-.06,y+rh/2+.125,a,7.2,fw='bold',ha='right',sp=1.12);para(ax,x0-.06,y+rh/2-.125,b,6.5,MUTE,ha='right',sp=1.12)
        for i,z in enumerate(c):
            k,t=z.split(':',1);fc,tc,_=K[k];p=FancyBboxPatch((X[i]+.025,y+.03),cw-.05,rh-.06,boxstyle='round,pad=0,rounding_size=.05',fc=fc,ec='#D5DBE4' if k=='no' else 'none',lw=.6,zorder=3);ax.add_patch(p);para(ax,X[i]+cw/2,y+rh/2,t,6.5,tc,sp=1.18,box=p)
    xl=(X[4]+cw+X[5])/2;ax.plot([xl,xl],[y0+.03,top+.86],color=INK,lw=1.2,ls=(0,(3,2)),zorder=2);para(ax,xl,top+.95,'Protocol fixed',7,fw='bold')
    xk=.17
    for k,wd in [('perf',.98),('grade',1.16),('id',1.16),('train',1.04),('no',.62)]:
        ax.add_patch(Rectangle((xk,.13),.16,.16,fc=K[k][0],ec='#AEB8C5',lw=.5));para(ax,xk+.22,.21,K[k][2],6.6,ha='left',sp=1.15);xk+=wd+.20
    save(fig,'study_design')

def data_flow():
    fig,ax=canvas(4.1);h=.66;y=3.36
    box(ax,.04,y,1.62,h,'51,340 rows excluded','grade missing or not\namong the three grades',fc='white',ec='#AEB8C5',tc=MUTE,bs=6.8)
    box(ax,2.06,y,1.66,h,'9,516,837 evidence rows','GUIDE training file',fc=LG,ec=G_)
    box(ax,4.55,y,1.68,h,'707,108 eligible incidents','145,586 positive (20.6%)',fc=LB,ec=B_)
    arr(ax,(2.06,y+h/2),(1.66,y+h/2),c='#8A94A3',ls=(0,(3,1.5)));arr(ax,(3.72,y+h/2),(4.55,y+h/2));para(ax,4.10,y+h/2+.17,'earliest row\nper incident',6.5,MUTE,sp=1.12)

    y=2.66;para(ax,.04,y+.36,'Split by time',7.8,fw='bold',ha='left')
    for x,w_,c,t,b,tc,fw in [(.04,.80,'#B9A9E0','Short','before 3 June\n15,842 incidents',INK,'bold'),(.88,.90,'#8FD0CC','+ Expanded','3 June\n59,116 incidents',INK,'bold'),(1.82,3.53,'#2F78B7','Replay window','4–16 June 2024 (13 complete days)\n626,851 incidents','white','bold'),(5.39,.84,'#D9E2EC','Partial day','17 June\n5,299 incidents',INK,'normal')]:
        ax.add_patch(Rectangle((x,y),w_,.24,fc=c,ec='none'));para(ax,x+w_/2,y+.12,t,7,tc,fw=fw);para(ax,x+w_/2,y-.15,b,6.6,sp=1.18)
    xm=1.82+3.53/2;poly(ax,[(5.39,3.36),(5.39,3.13),(xm,3.13),(xm,2.90)])

    arr(ax,(xm,2.36),(xm,2.17));para(ax,xm,2.07,'Split by organization: deterministic hash into six groups',7.8,fw='bold')
    c=rd('stream_day_counts').groupby('group').agg(i=('incidents','sum'),p=('positives','sum'));o=rd('overlap').set_index('stream');O={'dev':857,'0':806,'1':904,'2':828,'3':837,'4':888}
    x0=.92;sc=2.62/130000;yb=1.58;cx=[3.92,4.62,5.62]
    for x,t in zip(cx,['Positive','Organizations','In preliminary sample']): para(ax,x,1.87,t,6.6,MUTE)
    for k in ['dev','0','1','2','3','4']:
        d=k=='dev';col,dk=('#8FD0CC','#00807A') if d else ('#A9C8E6','#1F5C99');n,p=c.i[k],c.p[k];ym=yb+.085
        para(ax,x0-.06,ym,'Development' if d else f'Evaluation {k}',7,dk,ha='right',fw='bold')
        ax.add_patch(Rectangle((x0,yb),n*sc,.17,fc=col,ec='none'));ax.add_patch(Rectangle((x0,yb),p*sc,.17,fc=dk,ec='none'));para(ax,x0+n*sc-.04,ym,f'{n:,}',6.6,ha='right')
        para(ax,cx[0]+.14,ym,f'{100*p/n:.1f}%',6.8,ha='right');para(ax,cx[1],ym,f'{O[k]}',6.8);para(ax,cx[2]+.02,ym,f'{o.overlap[k]:,}',6.8,ha='right');para(ax,cx[2]+.42,ym,f'({100*o.overlap_fraction[k]:.1f}%)',6.8,ha='right')
        yb-=.24
        if d: yb-=.05;ax.plot([.04,6.23],[yb+.23]*2,color='#B7C0CC',lw=.7,ls=(0,(3,2)))
    ax.add_patch(Rectangle((x0,.09),.14,.11,fc='#1F5C99'));para(ax,x0+.19,.145,'positive incidents',6.6,ha='left');ax.add_patch(Rectangle((2.05,.09),.14,.11,fc='#A9C8E6'));para(ax,2.24,.145,'other incidents (bar length is proportional to count)',6.6,ha='left')
    save(fig,'data_flow')

def architecture():
    fig,ax=canvas(4.1);X=[.17,1.66,3.10,4.92];WD=[1.18,1.13,1.50,1.18];mid=[x+w/2 for x,w in zip(X,WD)]
    ax.add_patch(FancyBboxPatch((.03,1.06),6.21,2.98,boxstyle='round,pad=0,rounding_size=.08',fc='#FBFCFE',ec='#C9D1DB',lw=.9,zorder=0))
    para(ax,X[0],3.90,'Replay loop, days $\\mathbfit{t}$ = 0, …, 12',7.8,MUTE,ha='left',fw='bold');para(ax,X[3]+WD[3],3.90,'one run per stream, history, seed, and policy',6.8,MUTE,ha='right')
    y=2.90;h=.84;T=.125
    box(ax,X[0],y,WD[0],h,'Daily incidents','$n_t$ incidents with\nfive categorical\ndescriptors',fc=LB,ec=B_,top=T)
    box(ax,X[1],y,WD[1],h,'Scoring','classifier $f_t$\nranks the\nfull day',fc=LB,ec=B_,top=T)
    box(ax,X[2],y,WD[2],h,'Review allocation','$b_t=\\lceil 0.08\\,n_t\\rceil$ reviews',fc=LB,ec=B_,top=.085,gap=.015)
    for x,t,b,c in [(X[2]+.07,'Priority','top $b_t-a_t$','#1F6FB2'),(X[2]+.77,'Audit','$a_t$ random',A_)]: box(ax,x,y+.07,.66,.39,t,b,fc=c,ec=c,tc='white',bc='white',ts=7.2,bs=6.8,r=.04,z=6,gap=.02)
    box(ax,X[3],y,WD[3],h,'Simulated review','grades of the\n$b_t$ reviewed\nincidents',fc=LA,ec=A_,top=T)
    for i in range(3): arr(ax,(X[i]+WD[i],y+h/2),(X[i+1],y+h/2),c=B_)
    y2=1.38;h2=.84
    box(ax,X[0],y2,WD[0],h2,'Initial model','$f_0$ trained on the\nshort or expanded\nhistory',fc=LT,ec=T_,top=T)
    box(ax,X[1],y2,WD[1],h2,'Model update','one update\non newly\nreleased labels',fc=LT,ec=T_,top=T)
    box(ax,X[2],y2,WD[2],h2,'Monitoring','E2 estimates raw recall\nof the last released\ncohort (needs $a$ > 0)',fc=LV,ec=V_,top=T)
    box(ax,X[3],y2,WD[3],h2,'Label queue','labels released\non day $t+2$',fc=LA,ec=A_,top=T)
    arr(ax,(mid[3],y),(mid[3],y2+h2),c=A_);arr(ax,(X[3],y2+h2/2),(X[2]+WD[2],y2+h2/2),c=A_)
    poly(ax,[(mid[3],y2),(mid[3],y2-.14),(mid[1],y2-.14),(mid[1],y2)],c=A_)
    ym=(y+y2+h2)/2;arr(ax,(mid[1],y2+h2),(mid[1],y),c=T_);para(ax,mid[1]+.07,ym,'updated\nmodel',6.8,T_,ha='left',sp=1.15)
    arr(ax,(mid[2],y2+h2),(mid[2],y),c=V_);para(ax,mid[2]+.07,ym,'audit share $s_t$\n(adaptive policy)',6.8,V_,ha='left',sp=1.15)
    poly(ax,[(mid[0],y2+h2),(mid[0],ym),(mid[1]-.28,ym),(mid[1]-.28,y)],c=T_)
    box(ax,.03,.06,6.21,.62,fc=LG,ec='#8A94A3',ls=(0,(4,2)))
    para(ax,X[0],.455,'Offline evaluator',7.8,G_,ha='left',fw='bold');para(ax,X[0],.285,'sees all grades of the day',6.8,MUTE,ha='left')
    x=1.66
    for wd,t in [(1.02,'Normalized recall'),(.74,'Raw recall'),(.60,'AUROC'),(.92,'Detection yield'),(.80,'Target $T_{\\mathrm{last}}$')]: box(ax,x,.22,wd,.30,None,t,fc='white',ec='#AEB8C5',bs=7,r=.04);x+=wd+.09
    arr(ax,(mid[0],1.06),(mid[0],.68),c='#7A8696',ls=(0,(3,1.5)));para(ax,mid[0]+.08,.87,'all grades, evaluation only',6.8,MUTE,ha='left');para(ax,X[3]+WD[3],.87,'no path back to the policy or the model',6.8,R_,ha='right',fw='bold')
    save(fig,'architecture')

def sampling():
    fig,ax=canvas(3.8);hd=lambda y,l,t:(para(ax,.04,y,l,8.2,ha='left',fw='bold'),para(ax,.20,y,t,8.2,ha='left',fw='bold'))
    hd(3.70,'a','Who is reviewed: the ranked queue of one day (20% audit share, widths not to scale)')
    y=2.76;h=.42;x=[.20,2.02,3.16,6.20];cs=['#1F6FB2','#F0B95B','#F7DFB4']
    for i in range(3): ax.add_patch(Rectangle((x[i]+(.01 if i else 0),y),x[i+1]-x[i]-(.01 if i else 0),h,fc=cs[i],ec='none'))
    para(ax,(x[0]+x[1])/2,y+h/2,'Priority stratum\nranks up to $\\mathbfit{b-a}$',7.1,'white',fw='bold',sp=1.18);para(ax,(x[1]+x[2])/2,y+h/2,'In the top 10%,\nnot prioritized',7.1,sp=1.18);para(ax,(x[2]+x[3])/2,y+h/2,'All other incidents (90%)',7.1)
    para(ax,x[0],y+h+.10,'highest score',6.8,MUTE,ha='left');para(ax,x[3],y+h+.10,'lowest score',6.8,MUTE,ha='right')
    ax.plot([x[2]+.005]*2,[y-.03,y+h+.14],color=R_,lw=1.6,solid_capstyle='butt',zorder=6);para(ax,x[2],y+h+.24,'ranking cutoff $\\mathbfit{k}$ = $\\lceil$0.10 $\\mathbfit{n}$$\\rceil$',7.1,R_,fw='bold')

    yd=y-.10;ax.scatter(np.linspace(x[0]+.04,x[1]-.04,32),[yd]*32,s=8,color=B_,lw=0);xa=[x[1]+.26]+list(np.linspace(x[2]+.14,x[3]-.14,7)+np.array([0,.09,-.10,.07,-.05,.10,-.03]));ax.scatter(xa,[yd]*8,s=12,color='#C77700',lw=0)
    def brace(a,b,yy,t,c): ax.plot([a+.01,a+.01,b-.01,b-.01],[yy+.05,yy,yy,yy+.05],color=c,lw=1,solid_joinstyle='miter');para(ax,(a+b)/2,yy-.12,t,6.9,c)
    brace(x[0],x[1],y-.22,'all reviewed, $\\pi=1$',B_);brace(x[1]+.02,x[3],y-.22,'audit frame of $M=n-b+a$ incidents: simple random sample of $a$,  $\\pi=a/M$',A_)
    para(ax,(x[1]+x[2])/2+.02,y-.80,'few audits fall in this band,\nyet they carry the audit part\nof the E2 numerator',6.7,MUTE,sp=1.18)
    ax.plot([xa[0]]*2,[y-.60,y-.27],color='#8A94A3',lw=.8)
    box(ax,3.42,y-1.04,1.34,.54,'E0, reviewed only','every review counts once:\ntop ranks dominate',fc='#FDEDE6',ec='#D9480F',tc='#B93C0A',ts=7.2,bs=6.6,r=.04,gap=.03);box(ax,4.88,y-1.04,1.32,.54,'E2, audit weighted','each audit counts for\n$1/\\pi$ incidents',fc=LB,ec=B_,ts=7.2,bs=6.6,r=.04,gap=.03)
    hd(1.42,'b','What the estimate refers to: the cohort reviewed two days earlier, not the current day')
    yl=.88;X=[1.02,3.16,5.30];arr(ax,(.20,yl),(6.20,yl),c='#8A94A3',lw=1.2)
    for u,t in zip(X,['day $\\mathbfit{t}$ − 2','day $\\mathbfit{t}$ − 1','day $\\mathbfit{t}$']): ax.add_patch(Circle((u,yl),.055,fc='white',ec=INK,lw=1.2,zorder=4));para(ax,u,yl+.20,t,7.4,fw='bold')
    bw=1.80
    box(ax,X[0]-.82,.14,1.64,.46,'Cohort reviewed','target: recall on this day',fc=LV,ec=V_,ts=7.2,bs=6.8,r=.04,gap=.03);box(ax,X[2]-.90,.14,bw,.46,'Labels released, E2 computed','sets $s_t$ in adaptive policies',fc=LV,ec=V_,ts=7.2,bs=6.8,r=.04,gap=.03)
    arr(ax,(X[0]+.82,.37),(X[2]-.90,.37),c=V_);para(ax,3.16,.47,'two-day release delay',6.9,V_)
    for u in (X[0],X[2]): ax.plot([u,u],[.60,yl-.055],color=V_,lw=1)
    save(fig,'sampling_target')

def controls():
    fig,ax=canvas(3.1);X=[1.02,2.82,4.62];w_=1.52;yu,yf,h=1.72,.42,.60;mid=[x+w_/2 for x in X]
    for x in X: ax.add_patch(FancyBboxPatch((x-.07,yf-.08),w_+.14,yu+h-yf+.16,boxstyle='round,pad=0,rounding_size=.07',fc='#F7F9FC',ec='#DCE2EA',lw=.8,zorder=0))
    for y,t,s,c in [(yu,'Updated\nlearner','released labels\nenter the model',T_),(yf,'Frozen\nlearner','initial model\nkept for 13 days',G_)]: para(ax,.85,y+h/2+.14,t,7.8,c,ha='right',fw='bold',sp=1.1);para(ax,.85,y+h/2-.15,s,6.7,MUTE,ha='right',sp=1.12)
    for i,(x,n) in enumerate(zip(X,['Priority','20% audit','Random'])):
        g=i==1
        box(ax,x,yu,w_,h,n+', updated','reviews chosen by $f_0$' if i<2 else 'reviews drawn at random',fc='white' if g else LT,ec='#8A94A3' if g else T_,tc=MUTE if g else T_,ls=(0,(3,2)) if g else '-')
        box(ax,x,yf,w_,h,n+', frozen','same model as priority' if g else 'same reviewed incidents',fc=LG,ec='#7A8696',tc='#4A5565')
    ym=(yf+h+yu)/2
    for i,n in [(0,'C1'),(2,'C4')]: arr(ax,(mid[i],yf+h),(mid[i],yu),c=R_,style='<|-|>',lw=1.5);para(ax,mid[i]+.09,ym,n,8.6,R_,ha='left',fw='bold');para(ax,mid[i]+.31,ym,'effect of\nupdating',6.7,MUTE,ha='left',sp=1.12)
    yy=yf+h/2;arr(ax,(X[0]+w_,yy),(X[1],yy),c=A_,style='<|-|>',lw=1.5,ms=7);para(ax,(X[0]+w_+X[1])/2,yy+.15,'C5',8.6,A_,fw='bold')
    para(ax,(X[0]+w_+X[1])/2,yf-.21,'C5: negative control, expected ranking difference exactly 0',6.9,A_)
    yt=yu+h;ya=yt+.28;ax.plot([mid[0],mid[2]],[ya,ya],color=V_,lw=1.5,solid_capstyle='projecting')
    for m in (mid[0],mid[2]): arr(ax,(m,ya),(m,yt),c=V_,lw=1.5)
    para(ax,mid[1],ya+.13,'Post hoc comparison: random minus priority-selected labels, equal review volume',7.1,V_,fw='bold')
    save(fig,'control_design')
if __name__=='__main__':
    for f in (study_design,data_flow,architecture,sampling,controls): f()
