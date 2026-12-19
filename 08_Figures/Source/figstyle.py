import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd, numpy as np, itertools, os
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from matplotlib import _mathtext as _mt
if hasattr(_mt,'Output') and hasattr(_mt.Output,'to_vector'):
    _tv=_mt.Output.to_vector
    def _exact(self):
        """Matplotlib rounds the height of math text up to whole points, which lifts the line; keep it exact."""
        w,h,d=self.box.width,self.box.height,self.box.depth;v=_tv(self);u=np.ceil(h)-h
        return type(v)(w,h+d,d,[(*g[:-1],g[-1]-u) for g in v.glyphs],[(a,b-u,c,e) for a,b,c,e in v.rects])
    _mt.Output.to_vector=_exact
W=6.27
import glob
for _p in glob.glob('fonts/Lato-*.ttf'):
    if _p.split('Lato-')[-1] in('Regular.ttf','Bold.ttf','Italic.ttf','BoldItalic.ttf'): matplotlib.font_manager.fontManager.addfont(_p)
_f='Lato' if any('Lato'==f.name for f in matplotlib.font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':_f,'mathtext.fontset':'custom','mathtext.rm':_f,'mathtext.it':_f+':italic','mathtext.bf':_f+':bold','mathtext.bfit':_f+':italic:bold','mathtext.cal':_f,'mathtext.fallback':'stixsans','font.size':8,'axes.titlesize':8.2,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelsize':8,'xtick.labelsize':7.3,'ytick.labelsize':7.3,'legend.fontsize':7.3,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8A94A3','axes.linewidth':.7,'xtick.color':'#2B3440','ytick.color':'#2B3440','axes.labelcolor':'#2B3440','text.color':'#1D2530','xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.width':.6,'ytick.major.width':.6,'axes.grid':False,'grid.color':'#E6EAF0','grid.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':150,'axes.axisbelow':True})
INK='#1D2530';MUTE='#5B6675';GRID='#E6EAF0'
AD='adaptive_EWMA_tau35_k2p0';DE='decay_linear_a50_T06'
COL={'fixed_000':'#8DB3DA','fixed_010':'#66A0D6','fixed_020':'#3D86C6','fixed_040':'#1D5A9E','fixed_100':'#0B2747',DE:'#C77700',AD:'#C2255C','fixed_dev_share':'#5B6675'}
MK={'fixed_000':'v','fixed_010':'o','fixed_020':'o','fixed_040':'o','fixed_100':'^',DE:'s',AD:'D'}
NM={'fixed_000':'Priority only (0%)','fixed_010':'Fixed 10%','fixed_020':'Fixed 20%','fixed_040':'Fixed 40%','fixed_100':'Fully random (100%)',DE:'Decay',AD:'Adaptive','fixed_dev_share':'Constant 28%'}
POL=['fixed_000','fixed_010','fixed_020','fixed_040','fixed_100',DE,AD]
HC={'short':'#6C4AB6','expanded':'#00948E'};HM={'short':'o','expanded':'D'};HN={'short':'Short history','expanded':'Expanded history'}
E0C,E2C='#D9480F','#1F6FB2'
NR='true_recall_normalized';RR='true_recall_raw'
MN='−'
def rd(n,**k): return pd.read_csv('plot_data/'+n+'.csv',**k)
def lab(ax,t,x=0,y=1.0,dy=5): ax.set_title(t,loc='left',pad=dy)
def check(fig,name,allow=()):
    """Report text that leaves its box or the canvas, or overlaps other text."""
    fig.canvas.draw();r=fig.canvas.get_renderer();B=fig.bbox;T=[]
    X=[x for a in fig.axes for x in(a.xaxis,a.yaxis)];hid={l for x in X for k in x.majorTicks+x.minorTicks for l in(k.label1,k.label2)}-({k.label1 for x in X for k in x._update_ticks()} if any(a.axison for a in fig.axes) else set())
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        b=t.get_window_extent(r)
        if b.width<1: continue
        ax=t.axes
        if ax is not None and t in ax.texts and t.get_clip_on() and not ax.bbox.overlaps(b): continue
        if t in hid: continue
        T.append((t,b))
        if b.x0<B.x0-1 or b.x1>B.x1+1 or b.y0<B.y0-1 or b.y1>B.y1+1: print(f'  [{name}] off canvas: {t.get_text()[:40]!r}')
        p=getattr(t,'_box',None)
        if p is not None:
            q=p.get_window_extent(r)
            if b.x0<q.x0+1 or b.x1>q.x1-1 or b.y0<q.y0 or b.y1>q.y1: print(f'  [{name}] outside box: {t.get_text()[:40]!r} {b.width/q.width:.2f}x {b.height/q.height:.2f}')
    for (a,x),(b,y) in itertools.combinations(T,2):
        ox=min(x.x1,y.x1)-max(x.x0,y.x0);oy=min(x.y1,y.y1)-max(x.y0,y.y0)
        if ox>1.5 and oy>2.0: print(f'  [{name}] overlap: {a.get_text()[:30]!r} x {b.get_text()[:30]!r} ({ox:.0f},{oy:.0f})')
def ink(c):
    """Black or white text, whichever has the higher contrast on color c."""
    f=lambda v:v/12.92 if v<=.03928 else ((v+.055)/1.055)**2.4
    L=lambda q:.2126*f(q[0])+.7152*f(q[1])+.0722*f(q[2]);l=L(c);d=L(matplotlib.colors.to_rgb(INK))
    return 'white' if 1.05/(l+.05)>(l+.05)/(d+.05) else INK
def tidy(fig):
    """No tick marks without labels; shared x label and figure legend centered on the axes."""
    fig.canvas.draw()
    for a in fig.axes:
        if not a.axison: continue
        for k in 'xy':
            if not any(t.get_visible() and t.get_text() for t in getattr(a,f'get_{k}ticklabels')()): a.tick_params(axis=k,length=0)
    s=getattr(fig,'_supxlabel',None);r=fig.canvas.get_renderer();B=[a.get_position() for a in fig.axes];mid=(min(b.x0 for b in B)+max(b.x1 for b in B))/2
    if s is not None and s.get_text():
        H=fig.bbox.height;h=s.get_window_extent(r).height/H;low=min(a.get_tightbbox(r).y0 for a in fig.axes)/H
        s.set_x(mid);s.set_va('bottom');s.set_y(low-h-3/72/fig.get_figheight())
    for l in fig.legends:
        if getattr(l,'_mid',False):
            w=l.get_window_extent(r).width/fig.bbox.width;x=min(max(mid,w/2),1-w/2);y=l.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y1;l.set_bbox_to_anchor((x,y),fig.transFigure)
def clipped(fig,name):
    """Report data points that fall outside the axis limits."""
    for n,a in enumerate(fig.axes):
        if not a.axison: continue
        (x0,x1),(y0,y1)=sorted(a.get_xlim()),sorted(a.get_ylim());P=[l.get_xydata() for l in a.lines if l.get_transform()==a.transData and len(l.get_xdata())>2]+[np.asarray(c.get_offsets()) for c in a.collections if len(c.get_offsets()) and c.get_offset_transform()==a.transData]
        for p in P:
            p=np.ma.filled(np.ma.asarray(p,float),np.nan);ex,ey=1e-6*(x1-x0),1e-6*(y1-y0);k=((p[:,0]<x0-ex)|(p[:,0]>x1+ex)|(p[:,1]<y0-ey)|(p[:,1]>y1+ey)).sum()
            if k: print(f'  [{name}] axes {n}: {k} points outside the limits')
MINFS=6.4
def save(fig,name,small=0):
    tidy(fig);check(fig,name);clipped(fig,name);fs=[t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    if min(fs)<(small or MINFS): print(f'  [{name}] smallest text {min(fs):.1f} pt')
    r=fig.canvas.get_renderer();b=fig.get_tightbbox(r)
    if not any(a.axison for a in fig.axes): b=matplotlib.transforms.Bbox.union([o.get_window_extent(r) for a in fig.axes for o in list(a.patches)+list(a.lines)+list(a.texts)]).transformed(fig.dpi_scale_trans.inverted())
    w,h=fig.get_size_inches();m=.04
    if b.x0<-.005 or b.x1>w+.005: print(f'  [{name}] wider than the page: {b.x0:.3f} {b.x1:.3f}')
    bb=matplotlib.transforms.Bbox([[0,b.y0-m],[w,b.y1+m]]);os.makedirs('out',exist_ok=True)
    fig.savefig(f'out/{name}.pdf',dpi=600,bbox_inches=bb);fig.savefig(f'out/{name}.png',dpi=600,bbox_inches=bb);plt.close(fig);print(f'{name}: height {b.height+2*m:.2f} in, content {b.x0:.2f}-{b.x1:.2f} in')
def canvas(h,w=W):
    fig=plt.figure(figsize=(w,h));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,w);ax.set_ylim(0,h);ax.axis('off');return fig,ax
def para(ax,x,y,txt,fs,c=INK,ha='center',fw='normal',sp=1.22,z=5,box=None,**k):
    """Lines at equal baseline distance, centered on y (matplotlib spaces lines with math unevenly)."""
    L=txt.split('\n');p=fs*sp/72;o=[]
    for i,l in enumerate(L):
        t=ax.text(x,y+((len(L)-1)/2-i)*p-.35*fs/72,l,fontsize=fs,color=c,ha=ha,va='baseline',fontweight=fw,zorder=z,**k);t._box=box;o.append(t)
    return o
def box(ax,x,y,w,h,title=None,body=None,fc='white',ec='#8A94A3',tc=None,ts=7.8,bs=7,lw=1.0,r=.06,bc=INK,ls='-',z=3,sp=1.22,top=None,gap=.045):
    """Box with centered title and body; top (inches) fixes the distance of the title from the upper edge."""
    p=FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r}',fc=fc,ec=ec,lw=lw,ls=ls,zorder=z);ax.add_patch(p)
    nb=len(body.split('\n')) if body else 0;nt=len(title.split('\n')) if title else 0
    lt=ts*1.18/72;lb=bs*sp/72;g=gap if nb and nt else 0;tot=nt*lt+nb*lb+g;u=y+h-top if top is not None else y+h/2+tot/2
    if title: para(ax,x+w/2,u-nt*lt/2,title,ts,tc or ec,fw='bold',sp=1.18,z=z+2,box=p)
    if body: para(ax,x+w/2,u-nt*lt-g-nb*lb/2,body,bs,bc,sp=sp,z=z+2,box=p)
    return p
def arr(ax,a,b,c='#4A5565',lw=1.3,style='-|>',cs='arc3,rad=0',ls='-',ms=8,z=2):
    if ls!='-':
        a_,b_=np.array(a,float),np.array(b,float);u=(b_-a_)/np.linalg.norm(b_-a_);ax.plot(*zip(a_,b_-.09*u),color=c,lw=lw,ls=ls,zorder=z);a=tuple(b_-.11*u)
    p=FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=ms,lw=lw if ls=='-' else .6,color=c,connectionstyle=cs,shrinkA=0,shrinkB=0,zorder=z,joinstyle='miter');ax.add_patch(p);return p
def poly(ax,pts,c='#4A5565',lw=1.3,ls='-',ms=8,z=2):
    xs,ys=zip(*pts);ax.plot(xs[:-1],ys[:-1],color=c,lw=lw,ls=ls,solid_capstyle='butt',solid_joinstyle='miter',zorder=z);arr(ax,pts[-2],pts[-1],c,lw,ls=ls,ms=ms,z=z)
