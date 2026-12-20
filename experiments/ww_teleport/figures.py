"""Plot only measured values. Hollow circles in the block panels flag Slope MP limits."""
from report import OUT,STEPS,variants,rd
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.patches import Rectangle
D=rd(OUT/'fits.csv')
P=rd(OUT/'changes.csv')
S=rd(OUT/'summary.csv')
ink='#102b41'
sub='#445c70'
red='#b63d32'
blue='#0763a7'
teal='#147568'
grid='#dde6ed'
meth=[('ww','s',red,'WWFit (MLE)'),('slope','o',blue,'Slope MP')]
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':12,'axes.labelcolor':sub,
    'xtick.color':sub,'ytick.color':sub,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
    'axes.spines.top':False,'axes.axisbelow':True,'pdf.fonttype':42})
def text(f,x,y,s,size=12,c=ink,b=False,ha='left'):
    return f.text(x,y,s,ha=ha,va='center',color=c,fontsize=size,fontweight=('bold' if b else 'normal'))
def rule(f,y):
    f.add_artist(Line2D([.034,.966],[y,y],color='#c3d2df',lw=1,transform=f.transFigure))
def header(title,desc,num):
    f=plt.figure(figsize=(15.6,10.4))
    text(f,.035,.95,title,23,ink,True)
    text(f,.965,.951,f'WeightWatcher 0.9.3     /     {num:02d}',12,blue,True,'right')
    text(f,.036,.899,desc,12.8,sub)
    handles=[Line2D([],[],marker=m,linestyle='',color=c,ms=9,label=n) for _,m,c,n in meth]
    f.legend(handles=handles,loc='center right',bbox_to_anchor=(.969,.899),ncol=2,frameon=False,
             fontsize=12.5,handlelength=1,handletextpad=.5,columnspacing=1.2,borderaxespad=0)
    rule(f,.864)
    return f
def foot(f,l1,l2):
    rule(f,.105)
    text(f,.035,.07,l1,11.95,sub)
    text(f,.035,.035,l2,11.95,sub)
def base(ax):
    ax.set_xticks(np.arange(12))
    ax.set_xlim(-.55,11.55)
    ax.tick_params(length=0,pad=5,labelsize=10.7)
    ax.grid(axis='y',lw=.85,color=grid)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'.replace('-','−')))
def dots(ax,d,delta=False):
    for i,(key,m,c,_) in enumerate(meth):
        y=('delta_' if delta else '')+key+'_alpha'
        p=d[d[y].notna()]
        ax.scatter(p.block+(-.12 if not i else .12),p[y],s=40 if not i else 48,marker=m,
                   lw=.6,edgecolor='white',color=c,zorder=4)
        if i:
            lim=p[p.slope_bound_either if delta else p.slope_at_bound.eq(True)]
            ax.scatter(lim.block+.12,lim[y],s=46,marker='o',facecolor='white',edgecolor=c,lw=1.55,zorder=5)
            missing=d[d[y].isna()]
            ax.scatter(missing.block+.12,np.full(len(missing),.047),marker='x',s=27,color=sub,
                       transform=ax.get_xaxis_transform(),clip_on=False,zorder=5)
def overview():
    f=header('How much does teleportation change the power law exponent?',
        'MLP output projections   /   12 blocks   /   Change in α = after − before   /   Fermion Research, seed 0',1)
    for i,step in enumerate(STEPS[:4]):
        j=i%2
        x=.084+.464*j
        top=.771-(i//2)*.344
        a=P[(P.step==step)&(P.role=='Proj')]
        b=a[a.paired_both]
        text(f,x,top+.054,f'Step {step:,}',16.8,ink,True)
        text(f,x+.407,top+.054,f'{len(b)} paired',11.6,sub,False,'right')
        text(f,x,top+.018,'Median |Δα|',11.4,sub)
        for ii,(key,m,c,_) in enumerate(meth):
            v=b['delta_'+key+'_alpha'].abs().median()
            text(f,x+.108+.155*ii,top+.018,f'{"WWFit" if ii==0 else "Slope MP"}   {v:.4f}',11.8,c,True)
        ax=f.add_axes([x,top-.223,.407,.205])
        base(ax)
        ax.set_ylabel('Δα',labelpad=7)
        ax.axhline(0,color='#99aebd',lw=1.2)
        lo,hi=[(-.58,2.6),(-.008,.035),(-.031,.008),(-.009,.066)][i]
        vals=a[['delta_ww_alpha','delta_slope_alpha']].to_numpy()
        ax.set_ylim(min(lo,np.nanmin(vals)*1.09),max(hi,np.nanmax(vals)*1.1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        dots(ax,a,True)
        if i>=2:ax.set_xlabel('Transformer block',labelpad=6)
    foot(f,'Vertical scales differ. Dots show all available changes. Medians use blocks with both estimators at both checkpoints.',
         'A hollow circle marks a Slope MP limit on either side. A gray × marks a missing Slope MP pair. At step 50, WWFit block 0 goes from 161 to 57 tail values.')
    return f
def attention():
    f=header('Square keys and queries stay fixed during teleportation',
            'Power law exponent α   /   768 × 768 projections   /   Mean ± one sample SD across eligible blocks',2)
    subrows=[]
    for role in ['K','Q']:
        for step in STEPS:
            for v in variants(step)[:(2 if step==2265 else 1)]:
                r=S[(S.role==role)&(S.step==step)&(S.variant==v)].iloc[0]
                subrows.append(r)
    for x,v,align,c in [(.035,'Projection','left',sub),(.158,'Step','left',sub),(.341,'Paired','right',sub),
                       (.514,'Mean power law exponent α','center',sub),(.814,'WWFit (MLE)','right',red),(.963,'Slope MP','right',blue)]:
        text(f,x,.824,v,12.9,c,True,align)
    ylo=.172
    yhi=.795
    w=(yhi-ylo)/12
    y=lambda i:yhi-(i+.5)*w
    f.add_artist(Rectangle((.028,y(5.5)),.946,w*6,fc='#f1f6fa',ec='none',transform=f.transFigure,zorder=-3))
    ax=f.add_axes([.366,ylo,.296,yhi-ylo],facecolor='none')
    ax.set_ylim(11.5,-.5)
    lo=min(r[k+'_mean']-r[k+'_sd'] for r in subrows for k,*_ in meth)
    hi=max(r[k+'_mean']+r[k+'_sd'] for r in subrows for k,*_ in meth)
    ax.set_xlim(min(1.35,lo-.2),hi+.25)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8,integer=True))
    ax.axvline(2,ls=(0,(2,2)),lw=1.6,color=teal)
    ax.grid(axis='x',lw=.85,color=grid)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=6,labelsize=11)
    for i,r in enumerate(subrows):
        if i%6==0:text(f,.035,y(i+2.5),'Key' if i==0 else 'Query',15.4,ink,True)
        title=f'{r.step:,}'+({'raw':'  raw','eigen_swa':'  Eigen-SWA'}.get(r.variant,''))
        text(f,.158,y(i),title,12.5)
        text(f,.341,y(i),f'{r.paired}/12',12.3,sub,False,'right')
        for j,(k,m,c,_) in enumerate(meth):
            mu,sd=r[k+'_mean'],r[k+'_sd']
            ax.errorbar(mu,i+(.145 if j else -.145),xerr=sd,fmt=m,color=c,ms=7.9,
                        capsize=3,mec='white',mew=.7,elinewidth=1.65,zorder=4)
            text(f,.814 if not j else .963,y(i),f'{mu:.3f} ± {sd:.3f}',12.6,c,False,'right')
    foot(f,'Through step 1,800, each row shows the pre-teleport estimates. All 96 key and query pairs have identical weights across the teleport.',
         'The green reference marks α = 2. No eligible K or Q has fitted bulk–tail overlap. At step 2,265 the two rows compare raw weights and Eigen-SWA.')
    return f

def layers(step,page):
    a,b=variants(step)
    tel=step!=2265
    title=f'Step {step:,}   /   '+('Before and after teleportation' if tel else 'Raw weights and Eigen-SWA')
    f=header(title,'Power law exponent α by block   /   Matched vertical scales within each row   /   Green reference at α = 2',page)
    for j,n in enumerate(['Before teleport','After teleport'] if tel else ['Raw weights','Eigen-SWA']):
        text(f,.338+j*.432,.828,n,15.2,ink,True,'center')
    top=.8
    height=.1015
    for i,(role,name) in enumerate([('FC','MLP input'),('Proj','MLP output'),('K','Key'),('Q','Query'),('V','Value'),('O','Attn. output')]):
        data=D[(D.step==step)&(D.role==role)]
        vals=data[['ww_alpha','slope_alpha']].to_numpy()
        high=max(2,np.nanmax(vals))
        low=min(2,np.nanmin(vals))
        pad=max(.17,.125*(high-low))
        mid=top-(i+.5)*height
        text(f,.034,mid,name,12,ink,True)
        for j,v in enumerate((a,b)):
            ax=f.add_axes([.158+.432*j,mid-.040,.365,.080])
            base(ax)
            ax.set_ylim(low-pad,high+pad)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
            ax.axhline(2,ls=(0,(2,2)),lw=1.1,color=teal)
            if i!=5:ax.set_xticklabels([])
            else:ax.set_xlabel('Transformer block',labelpad=6)
            dots(ax,data[data.variant==v])
    foot(f,'Each point is a successful native fit. A hollow circle marks the Slope MP limit of 6.5. A gray × marks a failed Slope MP fit.',
         'The plots include successful short-tail fits. Summary means require at least one posterior member and 10 values at or above the Slope MP bulk-free cutoff.')
    return f
if __name__=='__main__':
    with PdfPages(OUT/'Teleport_WeightWatcher.pdf',metadata={'Title':'WeightWatcher on Fermion Research’s symmetry teleportation checkpoints'}) as pdf:
        for i,fun in enumerate([overview,attention]):
            f=fun();pdf.savefig(f)
            f.savefig(OUT/('Teleport_Alpha.png' if i==0 else 'Teleport_KQ.png'),dpi=165)
            plt.close(f)
        for i,step in enumerate(STEPS):
            f=layers(step,i+3);pdf.savefig(f);plt.close(f)
