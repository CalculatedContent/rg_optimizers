"""Figures from verified and unrounded Open-Sci measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import patheffects as pe
from scipy.stats import spearmanr

for f in Path('/usr/share/fonts/truetype/artifacts/inter').glob('*.ttf'):
    fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Inter','DejaVu Sans'],
    'axes.spines.top':False, 'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False, 'axes.axisbelow':True, 'axes.labelsize':13,
    'xtick.labelsize':11.5,'ytick.labelsize':11.5,'svg.fonttype':'none',
    'path.simplify':False,'lines.solid_capstyle':'round','lines.solid_joinstyle':'round'})
ink='#102b3a'; slate='#485e6a'; rule='#ccdadd'; grid='#dde6e8'; base='#FCFDFB'
blue='#1664ab'; verm='#bd4b16'; teal='#047660'; violet='#734791'
col={'K':blue,'Q':verm,'native':teal,'projections':teal}
names={'K':'Keys','Q':'Queries','native':'All weights','projections':'Projections'}
ests=['MLE','Slope-MP']
allmeans=pd.read_csv('OpenSci_130M_means.csv')
d=allmeans[allmeans.step.gt(2000)].copy()
mx=pd.read_csv('OpenSci_130M_matrices.csv')
mx=mx[mx.step.gt(2000)].copy()
def data(estimator,scope):
    return d[(d.estimator==estimator)&(d.scope==scope)].sort_values('step')
def text(f,x,y,t,size=12,color=ink,bold=False,ha='left',**kw):
    return f.text(x,y,t,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='center',**kw)
def hr(f,y,x=.052,w=.898):
    f.add_artist(Line2D([x,x+w],[y,y],transform=f.transFigure,lw=.8,color=rule))
def canvas(title,sub):
    f=plt.figure(figsize=(9,12),dpi=180,facecolor=base)
    text(f,.051,.964,'WEIGHTWATCHER   /   0.9.5',10.5,slate,True)
    text(f,.95,.964,'OPEN-SCI   /   130M   /   C4',10.5,slate,True,'right')
    hr(f,.942)
    text(f,.049,.903,title,26,ink,True)
    text(f,.052,.861,sub,12.5,slate)
    return f
def footer(f,one,two):
    hr(f,.079)
    text(f,.052,.054,one,10.6,slate)
    text(f,.052,.030,two,10.6,slate)
def axes(f,rect,steps=True,xt=True):
    a=f.add_axes(rect,facecolor='none')
    a.grid(axis='y',color=grid,lw=.85)
    a.tick_params(axis='both',colors=slate,length=0,pad=6)
    a.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
    if steps:
        a.set_xlim(2600,73400)
        a.set_xticks([4000,12000,24000,36000,48000,60000,72000])
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x/1000:g}k'))
        if not xt: a.tick_params(labelbottom=False)
        if xt: a.set_xlabel('Training step',color=slate,labelpad=8)
    return a
def yrange(lo,hi,frac=.11):
    diff=max(hi-lo,.01)
    return lo-frac*diff,hi+frac*diff
def ref(a):
    if a.get_ylim()[0]<=2<=a.get_ylim()[1]:
        a.axhline(2,color='#546371',linestyle=(0,(4,4)),lw=1.3,zorder=1.5)
def plotline(a,x,y,c,marker='o',lw=2,sz=4.6,**kw):
    a.plot(x,y,color=c,lw=lw,marker=marker,ms=sz,mec=base,mew=.65,zorder=4,**kw)
def dots(f,x,y,s,c,sym='o',fs=11.7):
    f.add_artist(Line2D([x],[y],marker=sym,color=c,ms=7.3,lw=0,transform=f.transFigure))
    text(f,x+.019,y,s,fs,c,True)
def export(f,name):
    f.savefig(name+'.jpg',facecolor=base,pil_kwargs={'quality':96,'subsampling':0})
    plt.close(f)
def overview():
    f=canvas('Open-Sci 130M through training','35 checkpoints from step 4,000 to 72,000   ·   WikiText-2 test   ·   64 × 256 targets')
    x=data('MLE','K')
    text(f,.052,.806,'Test perplexity',16,ink,True)
    text(f,.95,.806,f'{x.ppl.iloc[0]:.2f}  →  {x.ppl.iloc[-1]:.2f}',14,ink,True,'right')
    a=axes(f,[.112,.636,.832,.140],xt=False)
    plotline(a,x.step,x.ppl,ink,lw=2.05,sz=5.25)
    a.set_ylim(*yrange(x.ppl.min(),x.ppl.max()))
    for est,y in zip(ests,[.567,.325]):
        text(f,.052,y,est+'  α',16,ink,True)
        for scope,xx,mark in zip(['K','Q','native'],[.352,.535,.764],['o','D','s']):
            s=data(est,scope)
            dots(f,xx,y,names[scope]+'  '+format(s.gram_weighted.iloc[-1],'.2f'),col[scope],mark,11.1)
        a=axes(f,[.112,y-.185,.832,.153],xt=(est=='Slope-MP'))
        for sc,marker in [('native','s'),('K','o'),('Q','D')]:
            g=data(est,sc)
            plotline(a,g.step,g.gram_weighted,col[sc],marker,1.9,4.8)
        low,hi=a.get_ylim()
        if low>2 and low-2<.37*(hi-low):
            low=2-.1*(hi-2)
        a.set_ylim(low-.04*(hi-low),hi+.05*(hi-low))
        a.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,5,10]))
        ref(a)
    footer(f,'Means use Gram effective rank. Legend values are for step 72,000. Only valid fits enter each mean.',
           'The dashed line marks α = 2. The data files also include step 2,000 and the unnumbered release.')
    export(f,'OpenSci_130M_training')
def scatter():
    f=canvas('Mean α and test perplexity','Each point is one checkpoint. Color runs from early to late training.')
    cm=LinearSegmentedColormap.from_list('timeline',['#d39129','#bc583b','#744b8b','#163c7c'])
    norm=Normalize(4000,72000)
    for i,est in enumerate(ests):
        text(f,[.288,.753][i],.80,est,16,ink,True,'center')
    for n,sc in enumerate(['K','Q','native']):
        yy=[.606,.397,.188][n]
        for i,est in enumerate(ests):
            left=.112+.463*i
            a=axes(f,[left,yy,.368,.129],steps=False)
            g=data(est,sc).dropna(subset=['gram_weighted','ppl'])
            rho=spearmanr(g.gram_weighted,g.ppl).statistic
            text(f,left,yy+.151,names[sc],12.3,col[sc],True)
            text(f,left+.368,yy+.151,f'ρ = {rho:+.2f}',11.6,slate,True,'right')
            a.scatter(g.gram_weighted,g.ppl,c=g.step,s=43,cmap=cm,norm=norm,edgecolors=base,lw=.55,zorder=4)
            a.set_ylim(*yrange(d.ppl.min(),d.ppl.max(),.09))
            a.set_xlim(*yrange(g.gram_weighted.min(),g.gram_weighted.max(),.10))
            a.xaxis.set_major_locator(MaxNLocator(3,min_n_ticks=3))
            a.yaxis.set_major_locator(MaxNLocator(3,min_n_ticks=3))
            a.tick_params(axis='both',labelsize=10.4,pad=4)
            a.grid(axis='x',lw=.6,color=grid)
            if n==2: a.set_xlabel('Weighted mean α',labelpad=5,color=slate,fontsize=11.3)
    text(f,.024,.459,'WikiText-2 test perplexity',12,slate,False,'center',rotation=90)
    text(f,.054,.108,'Step 4,000',10.8,slate,True)
    a=f.add_axes([.218,.102,.563,.012])
    a.imshow(np.linspace(0,1,300)[None,:],aspect='auto',cmap=cm)
    a.set_axis_off()
    text(f,.947,.108,'Step 72,000',10.8,slate,True,'right')
    footer(f,'ρ is Spearman rank correlation across 35 numbered checkpoints. Horizontal scales vary by panel.',
        'Means use Gram effective rank. The data files also include step 2,000 and the unnumbered release.')
    export(f,'OpenSci_130M_perplexity')
def band():
    f=canvas('How much do blocks differ?','Keys and queries across 22 transformer blocks. Shading spans the middle 50% of valid fits.')
    for i,est in enumerate(ests):
        text(f,[.287,.746][i],.803,est,16,ink,True,'center')
    for n,sc in enumerate(['K','Q']):
        yy=[.535,.208][n]
        v=d[(d.scope==sc)]
        lo=min(2,v.layer_q25.min(),v.gram_weighted.min())
        hi=max(2,v.layer_q75.max(),v.gram_weighted.max())
        for i,est in enumerate(ests):
            g=data(est,sc)
            left=.107+.459*i
            a=axes(f,[left,yy,.38,.196],steps=False)
            text(f,left,yy+.225,names[sc],13.2,col[sc],True)
            text(f,left+.38,yy+.225,'α at 72k   '+format(g.gram_weighted.iloc[-1],'.2f'),11,slate,True,'right')
            a.fill_between(g.step.to_numpy(),g.layer_q25.to_numpy(),g.layer_q75.to_numpy(),alpha=.16,color=col[sc],lw=0)
            plotline(a,g.step,g.gram_weighted,col[sc],sz=3.6,lw=1.8)
            a.set_ylim(*yrange(lo,hi))
            a.set_xlim(2400,73600)
            a.set_xticks([4000,24000,48000,72000],['4k','24k','48k','72k'])
            a.tick_params(labelsize=10.8,pad=5)
            ref(a)
            if not i: a.set_ylabel('α',rotation=0,labelpad=10,va='center',color=ink,fontsize=14)
            if n: a.set_xlabel('Training step',fontsize=11,color=slate,labelpad=6)
            lo_n=int(g.weighted_valid.min());hi_n=int(g.weighted_valid.max())
            k=str(lo_n) if lo_n==hi_n else f'{lo_n}–{hi_n}'
            text(f,left+.19,yy-(.081 if n else .052),k+' of 22 blocks per step',10.8,slate,False,'center')
    footer(f,'Lines show Gram effective-rank-weighted means. Bands show the 25th–75th percentiles by block.',
            'The dashed line marks α = 2. Each panel shows 35 checkpoints from step 4,000 to 72,000.')
    export(f,'OpenSci_130M_blocks')

def individual():
    f=canvas('Keys and queries by block','Each cell shows one fitted α. Gray marks an unavailable estimate.')
    vals=mx[mx.ww_role.isin(['K','Q']) & mx.weight_ok].alpha
    high=np.ceil(vals.max()*2)/2
    low=1.0
    high=max(high,2.5)
    norm=TwoSlopeNorm(vmin=low,vcenter=2,vmax=high)
    cm=LinearSegmentedColormap.from_list('two',['#9d4221','#efab6d','#fff8d6','#8fadce','#0d467d'])
    cm.set_bad('#727781')
    for i,est in enumerate(ests):
        text(f,[.285,.748][i],.803,est,16,ink,True,'center')
    for n,sc in enumerate(['K','Q']):
        yy=[.511,.222][n]
        for i,est in enumerate(ests):
            g=mx[(mx.ww_estimator==est)&(mx.ww_role==sc)].copy()
            g['v']=g.alpha.where(g.weight_ok)
            a0=g.pivot(index='ww_block',columns='step',values='v').sort_index()
            assert a0.shape==(22,35)
            left=.105+.462*i
            a=f.add_axes([left,yy,.386,.218])
            text(f,left,yy+.242,names[sc],13,col[sc],True)
            text(f,left+.386,yy+.242,str(g.weight_ok.sum())+' / 770 fits',10.8,slate,False,'right')
            im=a.imshow(a0.to_numpy(),norm=norm,cmap=cm,aspect='auto',interpolation='nearest')
            a.set_xticks([0,10,22,34],['4k','24k','48k','72k'])
            a.set_yticks([0,5,10,15,21])
            a.tick_params(axis='both',colors=slate,length=0,pad=4,labelsize=10.5)
            if not i:a.set_ylabel('Block',color=slate,fontsize=11,labelpad=3)
            if n:a.set_xlabel('Training step',color=slate,fontsize=11,labelpad=4)
    a=f.add_axes([.15,.121,.725,.016])
    cb=f.colorbar(im,cax=a,orientation='horizontal')
    cb.outline.set_visible(False)
    cb.set_ticks([1,1.5,2,2+(high-2)*.5,high])
    cb.ax.tick_params(length=0,colors=slate,labelsize=10)
    text(f,.11,.129,'α',12,slate,True)
    footer(f,'The color scale changes at α = 2. Each panel covers the same 22 blocks and 35 numbered steps.',
         'The plots omit step 2,000 and the unnumbered release. The data files include both.')
    export(f,'OpenSci_130M_layers')

if __name__=='__main__':
    overview()
    scatter()
    band()
    individual()
