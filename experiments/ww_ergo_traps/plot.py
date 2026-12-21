"""Figures for the ERGO randomized-control experiment. Inputs are verified API outputs."""
from pathlib import Path
from summary import OUT, read
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle,Patch

INK='#122d43'
SUB='#435f72'
RED='#b63f31'
BLUE='#0765a8'
TEAL='#047463'
AMBER='#a06010'
GRID='#d7e3e9'
BAND='#ecf2f7'
GREY='#657b8c'
ROLES=[('K','Keys','1,024 × 8,192'),('Q','Queries','8,192 × 8,192')]
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':SUB,
    'xtick.color':SUB,'ytick.color':SUB,'axes.spines.left':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.spines.top':False,'axes.axisbelow':True,
    'axes.titlecolor':INK,'pdf.fonttype':42,'font.size':12})
def label(f,x,y,t,size=12,c=INK,strong=False,ha='left'):
    f.text(x,y,t,fontsize=size,color=c,weight='bold' if strong else 'normal',va='center',ha=ha)
def line(f,y):
    f.add_artist(Line2D([.033,.967],[y,y],color='#bdcfdc',lw=1,transform=f.transFigure))
def dot(color,marker,t):
    return Line2D([],[],linestyle='',marker=marker,ms=10,mfc=color,mec='white',label=t)
global_block=Patch(fc=BAND,ec='none',label='Global attention')
def page(title,subtitle,n,handles):
    fig=plt.figure(figsize=(15.8,10.4))
    label(fig,.034,.949,title,23.0,INK,True)
    label(fig,.966,.949,'WeightWatcher 0.9.3     /     '+str(n).zfill(2),12.3,BLUE,True,'right')
    label(fig,.035,.896,subtitle,12.8,SUB)
    if handles:
        fig.legend(handles=handles,ncol=len(handles),frameon=False,bbox_to_anchor=(.971,.897),loc='center right',
            fontsize=12,handlelength=1.35,handletextpad=.5,columnspacing=1.15,borderaxespad=0)
    line(fig,.859)
    return fig
def foot(f,a,b):
    line(f,.104)
    label(f,.035,.068,a,11.95,SUB)
    label(f,.035,.032,b,11.95,SUB)
def panel(f,j,role,desc,dims):
    x=.035+.486*j
    label(f,x,.817,f'{desc} ({role})',16.8,INK,True)
    label(f,x+.445,.816,dims,12.55,SUB,False,'right')
    return x
def grid(ax):
    ax.tick_params(length=0,pad=6,labelsize=11)
    ax.grid(axis='y',lw=.75,color=GRID)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
def blocks(f,x,bottom,height,ylab,xlab=True):
    a=f.add_axes([x+.052,bottom,.393,height])
    grid(a)
    a.set_xlim(-1,64)
    a.set_xticks([0,8,16,24,32,40,48,56,63])
    for z in range(3,64,4):a.axvspan(z-.47,z+.47,ec='none',color=BAND,zorder=-5)
    if xlab:a.set_xlabel('Transformer block',labelpad=6)
    else:a.set_xticklabels([])
    a.set_ylabel(ylab,labelpad=8)
    return a
def erg(d):
    g=d.dropna(subset=['ERG_rank_old','ERG_rank_new','slope_k']).copy()
    improved=(g.abs_gap_new<g.abs_gap_old).sum()
    f=page('The trace-log ERG rank follows the fitted tail count',
           f'Amazon Ergo   /   Smaller absolute gap in {improved} of {len(g)} eligible projections',
           3,[dot(RED,'s','Frobenius scale'),dot(BLUE,'o','Trace-log scale'),dot(INK,'D','Slope MP count'),global_block])
    for j,(r,desc,dims) in enumerate(ROLES):
        x=panel(f,j,r,desc,dims)
        v=g[g.role==r]
        a=blocks(f,x,.449,.316,'Rank')
        for col,mark,c,off,s in [('ERG_rank_old','s',RED,-.15,33),('ERG_rank_new','o',BLUE,.13,39),('slope_k','D',INK,-.08,17)]:
            a.scatter(v.block+off,v[col],s=s,lw=.4,ec='white',c=c,marker=mark,zorder=4)
        a.set_ylim(0,v[['ERG_rank_old','ERG_rank_new','slope_k']].max().max()*1.085)
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{int(v):,}'))
        for xx,t,ha,c in [(0,'Rank agreement','left',SUB),(.319,'Frobenius','right',RED),(.445,'Trace-log','right',BLUE)]:
            label(f,x+xx,.332,t,12.4,c,True,ha)
        for k,title in enumerate(['Median absolute gap','Median gap as % of count','Within 10% of fitted count']):
            y=.28-.056*k
            label(f,x,y,title,12.4)
            for h,(m,c) in enumerate([('old',RED),('new',BLUE)]):
                gap=v['abs_gap_'+m]
                frac=gap/v.slope_k
                st=[f'{gap.median():,.1f}'.removesuffix('.0'),f'{frac.median():.1%}',f'{int((frac<=.1).sum())} / {len(v)}'][k]
                label(f,x+[.319,.445][h],y,st,13.1,c,True,'right')
    missing=', '.join(str(v) for v in d.loc[d.ERG_gap_new.isna() & (d.role=='K'),'block'])
    foot(f,'The signed gap is the ERG crossing rank minus the Slope MP tail count. Small gaps show internal consistency. They cannot establish a power law.',
        f'No new ERG gap is available for keys in blocks {missing}. Percentages use each layer’s own fitted count before taking the median.')
    return f
def trap_page(d,draws):
    good=draws[draws.random_mp_ok]
    total=int(good.num_traps.sum())
    detections=good[good.num_traps>0][['role','block']].drop_duplicates()
    n=len(detections)
    title=(f'Amazon Ergo   /   No traps detected in {len(d)} K and Q matrices' if not n
           else f'Amazon Ergo   /   Correlation traps in {n} of {len(d)} attention matrices')
    f=page(title,f'BF16 weights   /   64 blocks   /   {len(good)} valid shuffles',
           1,[dot(BLUE,'o','Main shuffle'),dot(GREY,'o','Repeat'),Line2D([],[],color=RED,lw=1.5,ls='--',label='Trap threshold'),global_block])
    for j,(r,desc,dims) in enumerate(ROLES):
        x=panel(f,j,r,desc,dims)
        b=d[d.role==r]
        u=good[good.role==r]
        main=u[u.rep==0]
        other=u[u.rep!=0]
        ax=blocks(f,x,.438,.273,'Shuffled maximum / trap threshold')
        y=u.rand_max_over_threshold
        low=np.floor(min(.975,float(good.rand_max_over_threshold.min()))*100)/100
        high=np.ceil(max(1.,float(good.rand_max_over_threshold.max()))*100)/100
        ax.set_ylim(low-.001,high+.005)
        ax.set_yticks(np.arange(low,high+.001,.01))
        ax.axhline(1,lw=1.65,ls=(0,(3,3)),color=RED,zorder=2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t,p:f'{t:.0%}'))
        ax.scatter(other.block,other.rand_max_over_threshold,s=17,marker='o',edgecolor='none',color=GREY,alpha=.58,zorder=3)
        ax.scatter(main.block,main.rand_max_over_threshold,s=39,marker='o',edgecolor='white',lw=.6,c=BLUE,zorder=4)
        hits=u[u.num_traps>0]
        if len(hits):
            ax.scatter(hits.block,hits.rand_max_over_threshold,s=55,marker='D',edgecolor='white',lw=.7,color=RED,zorder=5)
        label(f,x,.759,f'{int(main.num_traps.sum())} traps in {len(main)} matrices',15.3,TEAL if main.num_traps.sum()==0 else INK,True)
        label(f,x+.445,.759,f'{len(other)} repeat shuffles',12,SUB,False,'right')
        for offset,title,ha,c in [(0,'Results','left',SUB),(.32,'Main','right',BLUE),(.445,'Repeats','right',GREY)]:
            label(f,x+offset,.326,title,12.65,c,True,ha)
        for i,name in enumerate(['Matrices checked','Shuffles with ≥1 trap','Closest to the threshold' if y.max()<=1 else 'Largest ratio to threshold','Median random distance']):
            yy=.279-i*.045
            label(f,x,yy,name,12.25)
            for h,(g,c) in enumerate([(main,BLUE),(other,GREY)]):
                v=[f'{g.block.nunique()}',f'{sum(g.num_traps.gt(0))} / {len(g)}',f'{g.rand_max_over_threshold.max():.2%}',f'{g.rand_distance.median():.4f}'][i]
                label(f,x+[.32,.445][h],yy,v,12.55,c,True,'right')
    foot(f,'WeightWatcher shuffles all entries within a matrix. A trap is a shuffled eigenvalue above its fitted Marchenko–Pastur edge plus the finite-size correction.',
        'A point over 100% indicates at least one trap. Four extra shuffles cover every key. One extra shuffle covers eight queries. The scope is limited to K and Q.')
    return f

def distance(d):
    below=d[(d.role=='Q') & (d.slope_alpha<2)]
    triggered=int((below.max_traps>0).sum())
    f=page('How far does each spectrum move after shuffling?',
          f'{len(below)} of 64 queries have α < 2. Of these, {triggered} triggered the trap test.',2,
          [dot(TEAL,'o','Random distance'),dot(BLUE,'o','Slope MP α'),global_block])
    for j,(r,desc,dims) in enumerate(ROLES):
        x=panel(f,j,r,desc,dims)
        v=d[d.role==r]
        m=v.dropna(subset=['slope_alpha'])
        for k,(measure,c,ylab,low_y) in enumerate([('rand_distance',TEAL,'Random distance',.536),('slope_alpha',BLUE,'Power law exponent α',.23)]):
            a=blocks(f,x,low_y,.224,ylab,k==1)
            data=v.dropna(subset=[measure])
            a.scatter(data.block,data[measure],c=c,s=35,lw=.6,edgecolor='white',zorder=5)
            if k==0:
                a.axhline(v[measure].median(),color=TEAL,linestyle=(0,(2,3)),lw=1.25)
            else:
                a.axhline(2,color=BLUE,linestyle=(0,(2,3)),lw=1.25)
                bad=v[v.slope_alpha.isna()]
                a.scatter(bad.block,np.full(len(bad),.05),s=28,marker='x',lw=1.5,color=GREY,transform=a.get_xaxis_transform())
            lo=min(data[measure].min(),2 if k else np.inf)
            hi=max(data[measure].max(),2 if k else 0)
            a.set_ylim(lo-(hi-lo)*.105,hi+(hi-lo)*.105)
        rho=m.rand_distance.corr(m.slope_alpha,method='spearman')
        label(f,x,.147,f'Median distance   {v.rand_distance.median():.4f}',12.7,TEAL,True)
        label(f,x+.445,.147,f'Spearman ρ with α   {rho:+.3f}   (n = {len(m)})',12.35,SUB,True,'right')
    foot(f,'Random distance compares the original and shuffled spectra using the Jensen–Shannon distance between normalized, ordered eigenvalues.',
         'Dotted lines mark median distance and α = 2. Gray crosses mark failed fits. Distances and correlations use the first shuffle of each matrix.')
    return f

if __name__=='__main__':
    d=read(OUT/'diagnostics.csv')
    raw=read(OUT/'shuffles.csv')
    assert d.shape[0]==128 and raw.shape[0]==392 and raw.random_mp_ok.all()
    with PdfPages(OUT/'Ergo_Traps.pdf',metadata={'Title':'Amazon Ergo — Correlation traps, random distance and the ERG rank gap'}) as pdf:
        for name,make in [('Ergo_Traps',lambda:trap_page(d,raw)),('Ergo_Random_Distance',lambda:distance(d)),('Ergo_ERG',lambda:erg(d))]:
            fig=make()
            pdf.savefig(fig)
            fig.savefig(OUT/(name+'.png'),dpi=165)
            plt.close(fig)
