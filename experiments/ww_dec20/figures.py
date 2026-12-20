"""Overview and one layer-level page per model. Reads the checked paired results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
from report import LABEL, OUT
import sys
from scorepage import scorepage

INK='#102b40'
SUB='#425b71'
RED='#b73d32'
BLUE='#0666ad'
TEAL='#127567'
RULE='#c5d3e0'
LIGHT='#eff5fa'
GRID='#dae4ed'
METHODS=[('ww','s',RED,'WWFit (MLE)'),('slope','o',BLUE,'Slope MP')]
MODELS=['intellect','glimmer','cascade','relic','matilda']
NAMES={'glimmer':'Muse Glimmer 1.5','cascade':'Nemotron Cascade 3','intellect':'INTELLECT-4',
       'relic':'Relic-Y2K Chat','matilda':'Matilda Quokka 1'}
LAB={'intellect':'Prime Intellect  ·  284B','glimmer':'Meta  ·  30B','cascade':'NVIDIA  ·  30B',
     'relic':'General Reasoning  ·  20B','matilda':'Maincode  ·  40B'}
N={'glimmer':52,'cascade':52,'relic':50,'matilda':96,'intellect':43}
ROLES={'K':'Key','Q':'Query','QA':'Query A','QB':'Query B','KV':'Shared KV'}
DESC={'intellect':'Each block has two query factors and a shared key/value matrix. These are three distinct fits.',
      'glimmer':'The text decoder has 52 blocks. Every fourth block uses full attention. The vision encoder is excluded.',
      'cascade':'Six of the 52 blocks contain attention. Only those six blocks have key and query projections.',
      'relic':'Every fifth block uses full attention. The other 40 blocks use sliding windows.',
      'matilda':'The model has 24 full-attention blocks and 72 linear-attention blocks. Query gate rows are excluded.'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':INK,
 'xtick.color':SUB,'ytick.color':INK,'axes.spines.right':False,'axes.spines.top':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,'axes.unicode_minus':True,
 'axes.titlecolor':INK,'figure.facecolor':'white','axes.axisbelow':True})

def txt(fig,x,y,s,fs=12,c=INK,b=False,ha='left'):
    fig.text(x,y,s,va='center',ha=ha,size=fs,color=c,weight='bold' if b else 'normal')
def rule(fig,y):
    fig.add_artist(Line2D([.027,.973],[y,y],transform=fig.transFigure,color=RULE,lw=1))
def header(title,detail,badge):
    fig=plt.figure(figsize=(16.6,10.8))
    txt(fig,.029,.951,title,23,INK,True)
    txt(fig,.971,.950,badge,15,BLUE,True,'right')
    txt(fig,.03,.902,detail,12.6,SUB)
    rule(fig,.865)
    return fig
def legend(fig,x=.97,y=.90):
    hh=[Line2D([],[],ls='',marker=m,mfc=c,mec='white',ms=11,label=t) for _,m,c,t in METHODS]
    hh.append(Line2D([],[],ls=(0,(2,2)),lw=1.6,color=TEAL,label='α = 2'))
    fig.legend(handles=hh,ncol=3,frameon=False,bbox_to_anchor=(x,y),loc='center right',
               fontsize=12.5,borderaxespad=0,handlelength=1.25,handletextpad=.45,columnspacing=1.4)

def role_name(r):
    if r.key=='matilda': return r.group.capitalize()+' '+ROLES[r.role].lower()
    return ROLES[r.role]

def ordered(ss):
    return pd.concat([ss[ss.key==k] for k in MODELS],ignore_index=True)
def val(r,key):
    mu,sd=r[key+'_mean'],r[key+'_sd']
    return '—' if not np.isfinite(mu) else (f'{mu:.3f} ± {sd:.3f}' if np.isfinite(sd) else f'{mu:.3f}')
def overview(ss):
    ss=ordered(ss)
    qb=ss[(ss.key=='intellect')&(ss.role=='QB')].iloc[0]
    fig=header('Power-law exponents in five new language models',
               f'December 17–18, 2026 releases    /    BF16 weights    /    {ss.paired.sum():,} of {ss.total.sum():,} matrices paired',
               'WeightWatcher 0.9.3')
    legend(fig)
    y0=.170
    y1=.802
    width=(y1-y0)/len(ss)
    def pos(z):return y1-(z+.5)*width
    for x,name,align,col in [(.03,'Checkpoint','left',SUB),(.237,'Projection','left',SUB),(.398,'Paired','right',SUB),(.558,'Mean power law exponent α','center',SUB),(.824,'WWFit (MLE)','right',RED),(.967,'Slope MP','right',BLUE)]:
        txt(fig,x,.830,name,12.6,col,True,align)
    for i,k in enumerate(MODELS):
        sel=ss.index[ss.key==k].to_numpy()
        if len(sel)==0: continue
        mid=pos(sel.mean())
        if i%2==0:
            fig.add_artist(Rectangle((.025,pos(sel[-1]+.5)),.95,width*len(sel),fc=LIGHT,ec='none',zorder=-5,transform=fig.transFigure))
        txt(fig,.031,mid+.012,NAMES[k],13.2,INK,True)
        txt(fig,.031,mid-.0135,LAB[k],11.65,SUB)
    ax=fig.add_axes([.417,y0,.281,y1-y0],facecolor='none')
    a=min(1.8,*[(ss[k+'_mean']-ss[k+'_sd'].fillna(0)).min() for k,*_ in METHODS])
    b=max(2.2,*[(ss[k+'_mean']+ss[k+'_sd'].fillna(0)).max() for k,*_ in METHODS])
    ax.set_xlim(a-(b-a)*.045,b+(b-a)*.04)
    ax.set_ylim(len(ss)-.5,-.5)
    ax.set_yticks([])
    ax.grid(axis='x',lw=.8,color=GRID)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10,min_n_ticks=4,integer=True))
    ax.tick_params(length=0,pad=6,labelsize=11)
    ax.axvline(2,lw=1.6,ls=(0,(2,2)),color=TEAL)
    for i,r in ss.iterrows():
        txt(fig,.237,pos(i),role_name(r),12.75)
        txt(fig,.398,pos(i),f'{r.paired}/{r.total}',12.2,SUB,ha='right')
        for j,(key,m,c,_) in enumerate(METHODS):
            mu=r[key+'_mean']
            sd=r[key+'_sd']
            if np.isfinite(mu):
                ax.errorbar(mu,i+(.15 if j else -.15),xerr=sd if np.isfinite(sd) else None,
                    fmt=m,ms=8.0,mec='white',mew=.7,capsize=3,elinewidth=1.7,color=c,zorder=5)
            txt(fig,.824 if not j else .967,pos(i),val(r,key),12.3,c,False,'right')
    rule(fig,.112)
    txt(fig,.03,.079,'Each pair uses the same matrix. Whiskers show ±1 sample standard deviation across eligible layers. The reference line marks α = 2.',12,SUB)
    txt(fig,.03,.042,f'INTELLECT-4 has {qb.slope_at_bound} of {qb.paired} Query B estimates at the Slope MP limit of 6.5. Page 7 shows limits and fit diagnostics for every group.',12,SUB)
    return fig

def detail(df,ss,key):
    b=ss[ss.key==key].reset_index(drop=True)
    n=len(b)
    fig=header(NAMES[key]+'   /   '+LAB[key],DESC[key],f'{b.paired.sum()} of {b.total.sum()} paired')
    legend(fig,.969,.830)
    txt(fig,.03,.829,'Power law exponent α by transformer block',14.3,INK,True)
    top=.793
    base=.181
    band=(top-base)/n
    for i,r in b.iterrows():
        t=top-i*band
        mid=t-.5*band
        d=df[(df.key==key)&(df.group==r.group)&(df.role==r.role)]
        pair=d[d.paired]
        gone=d[~d.paired]
        txt(fig,.030,mid+.030,role_name(r),14.3,INK,True)
        txt(fig,.030,mid,f'{int(r.rows):,} × {int(r["columns"]):,}',11.7,SUB)
        txt(fig,.030,mid-.030,f'{r.paired}/{r.total} paired',11.7,SUB)
        ax=fig.add_axes([.203,t-band+.012,.575,band-.028])
        if len(pair):
            vals=pair[['ww_alpha','slope_alpha']].to_numpy()
            low=min(2,vals.min())
            high=max(2,vals.max())
        else:
            low,high=1.5,2.5
        padding=max(.13,.10*(high-low))
        ax.set_ylim(low-padding,high+padding)
        ax.set_xlim(-.85,N[key]-.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if n<=2 else 3,min_n_ticks=3))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
        ax.tick_params(length=0,pad=5,labelsize=11.1)
        ax.grid(axis='y',lw=.8,color=GRID)
        ax.axhline(2,lw=1.45,color=TEAL,ls=(0,(2,2)))
        if key=='cascade':
            ticks=sorted(d.block.unique())
        elif key=='matilda':
            ticks=[0,12,24,36,48,60,72,84,95]
        else:
            ticks=[0,8,16,24,32,40]+([48] if N[key]>50 else [])
            if N[key]-1-ticks[-1]<4: ticks[-1]=N[key]-1
            else:ticks.append(N[key]-1)
        ax.set_xticks(ticks)
        if i<n-1:
            ax.set_xticklabels([])
            rule(fig,t-band)
        else:ax.set_xlabel('Transformer block',labelpad=6)
        for j,(col,mark,c,label) in enumerate(METHODS):
            ax.scatter(pair.block+(.115 if j else -.115),pair[col+'_alpha'],s=39 if j else 33,
                       marker=mark,color=c,edgecolor='white',lw=.55,zorder=4+j)
            txt(fig,.965,mid+(.018 if not j else -.018),val(r,col),13.0,c,True,'right')
        bound=pair[pair.slope_at_bound.eq(True)]
        if len(bound):
            ax.scatter(bound.block+.115,bound.slope_alpha,s=49,marker='o',facecolor='white',
                       edgecolor=BLUE,lw=1.6,zorder=6)
        if len(gone):
            ax.scatter(gone.block,np.full(len(gone),.019),s=27,marker='x',color='#667d92',lw=1.4,
                    transform=ax.get_xaxis_transform(),clip_on=False)
    txt(fig,.968,.782,'Mean α ± SD',11.3,SUB,True,'right')
    rule(fig,.100)
    txt(fig,.03,.067,'A hollow circle marks a Slope MP estimate at its limit. A gray × marks an unpaired matrix. Vertical scales vary by projection.',11.8,SUB)
    txt(fig,.03,.032,'The α = 2 line is a theoretical reference. Its proximity does not establish the accuracy of an estimate.',11.8,SUB)
    return fig

if __name__=='__main__':
    df=pd.read_csv(OUT/'fits.csv',float_precision='round_trip')
    ss=pd.read_csv(OUT/'summary.csv',float_precision='round_trip')
    with PdfPages(OUT/'WeightWatcher_Five_Models.pdf',metadata={'Title':'WeightWatcher on five December 2026 model releases'}) as pages:
        f=overview(ss)
        f.savefig(OUT/'WeightWatcher_Five_Models.png',dpi=175)
        pages.savefig(f)
        plt.close(f)
        for key in MODELS:
            f=detail(df,ss,key)
            pages.savefig(f)
            plt.close(f)
        f=scorepage(ss,sys.modules[__name__])
        pages.savefig(f)
        plt.close(f)
