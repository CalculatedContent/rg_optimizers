"""Layer-level estimates and arithmetic means on matched matrices."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FuncFormatter

ink='#112c42'
sub='#405b70'
red='#bb4032'
blue='#0464ae'
line='#dce5ec'
teal='#207165'
band='#e7eef5'
methods=[('ww','s',red,'WWFit (MLE)'),('slope','o',blue,'Slope MP')]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,'axes.labelcolor':ink,
 'xtick.color':sub,'ytick.color':ink,'axes.spines.right':False,'axes.spines.top':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,'axes.unicode_minus':True,
 'axes.titlecolor':ink,'figure.facecolor':'white','svg.fonttype':'none','axes.axisbelow':True})

def draw(df,summary,dest):
    subgroups=['all','local','global']
    paired=df[df.paired].copy()
    cols=['ww_alpha','slope_alpha']
    fig=plt.figure(figsize=(16,10.5))
    def txt(x,y,s,fs=12,c=ink,w='normal',ha='left'):
        return fig.text(x,y,s,size=fs,color=c,weight=w,ha=ha,va='center')
    def rule(y):
        fig.add_artist(Line2D([.031,.969],[y,y],transform=fig.transFigure,color='#c5d3df',lw=1))
    txt(.031,.949,'Power-law exponents across Amazon Ergo’s 64 blocks',24,ink,'bold')
    txt(.969,.949,'WeightWatcher 0.9.3',15,blue,'bold','right')
    txt(.032,.899,'Ergo-1.0   /   1.1T parameters   /   BF16',13,sub)
    handles=[Line2D([],[],linestyle='',marker=m,mfc=c,mec='white',markersize=11,label=t) for _,m,c,t in methods]+[
        Line2D([],[],linestyle=(0,(2,2)),color=teal,lw=1.6,label='α = 2'),
        Patch(fc=band,ec='none',label='Global block')]
    fig.legend(handles=handles,frameon=False,ncol=4,fontsize=12.4,handlelength=1.25,handletextpad=.4,columnspacing=1.55,
               bbox_to_anchor=(.969,.899),loc='center right',borderaxespad=0)
    rule(.862)
    bounds=[]
    for role in ('K','Q'):
        x=paired[paired.role==role][cols].to_numpy().flatten()
        lo=min(2,np.nanmin(x))
        hi=max(2,np.nanmax(x))
        pad=max(.12,(hi-lo)*.065)
        bounds.append((lo-pad,hi+pad))
    if (bounds[0][1]-bounds[0][0])/(bounds[1][1]-bounds[1][0])>0.58 and (bounds[0][1]-bounds[0][0])/(bounds[1][1]-bounds[1][0])<1.72:
        bounds=[(min(a for a,b in bounds),max(b for a,b in bounds))]*2
    for j,(role,title,dims) in enumerate([('K','Keys (K)','1,024 × 8,192'),('Q','Queries (Q)','8,192 × 8,192')]):
        x0=.032+.487*j
        x1=x0+.449
        b=paired[paired.role==role]
        txt(x0,.818,title,17,ink,'bold')
        txt(x1,.816,f'{dims}    ·    {len(b)}/64 paired',12.5,sub,ha='right')
        ax=fig.add_axes([x0+.040,.482,.408,.287])
        ax.set_ylim(*bounds[j])
        ax.set_xlim(-1,64)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
        ax.set_xticks([0,8,16,24,32,40,48,56,63])
        ax.tick_params(length=0,pad=5,labelsize=11.5)
        ax.grid(axis='y',linewidth=.7,color=line)
        ax.set_ylabel('Power-law exponent α',size=12.6,labelpad=6)
        ax.set_xlabel('Transformer block',size=12.5,labelpad=6)
        for ix in range(3,64,4):
            ax.axvspan(ix-.5,ix+.5,facecolor=band,edgecolor='none',zorder=0)
        ax.axhline(2,color=teal,ls=(0,(2,2)),lw=1.55,zorder=1)
        for n,(key,marker,color,name) in enumerate(methods):
            ax.scatter(b.block+(.155 if n else -.155),b[key+'_alpha'],s=38 if n else 31,
                       marker=marker,facecolor=color,edgecolors='white',lw=.48,zorder=5+n)
    rule(.393)
    txt(.032,.355,'Mean α by attention type',16.8,ink,'bold')
    txt(.968,.355,'Bars show ±1 standard deviation across the paired blocks.',12.5,sub,ha='right')
    def mean_range(ss):
        vv=[(r[key+'_mean']-r[key+'_sd'],r[key+'_mean']+r[key+'_sd']) for _,r in ss.iterrows() for key,*_ in methods]
        a=min(2,*[u for u,v in vv])
        b=max(2,*[v for u,v in vv])
        pad=max((b-a)*.075,.1)
        return a-pad,b+pad
    for j,role in enumerate(['K','Q']):
        base=.032+.487*j
        ss=summary[summary.role==role].set_index('attention').loc[subgroups]
        ax=fig.add_axes([base+.110,.120,.207,.184])
        ax.set_ylim(-.57,2.57)
        ax.set_xlim(*mean_range(summary if bounds[0]==bounds[1] else ss))
        ax.tick_params(length=0,pad=6,labelsize=11.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
        ax.set_yticks([])
        ax.grid(axis='x',color=line,lw=.7)
        ax.axvline(2,ls=(0,(2,2)),lw=1.4,color=teal)
        for z,(group,r) in enumerate(ss.iterrows()):
            y=2-z
            fy=.120+(y+.57)*.184/3.14
            txt(base,fy,{'all':'All','local':'Local','global':'Global'}[group],12.9,ink,'bold' if z==0 else 'normal')
            txt(base+.096,fy,f"{int(r.paired)}/{int(r.total)}",11,sub,ha='right')
            for a,(key,marker,color,name) in enumerate(methods):
                loc=y+(.168 if a==0 else -.168)
                val,sd=r[key+'_mean'],r[key+'_sd']
                ax.errorbar(val,loc,xerr=sd,fmt=marker,ms=7.6,mec='white',mew=.7,
                            capsize=3.5,elinewidth=1.7,color=color,zorder=4)
                txt(base+.446,.120+(loc+.57)*.184/3.14,f'{val:.3f} ± {sd:.3f}',12,color,'bold' if z==0 else 'normal','right')
    rule(.064)
    txt(.032,.033,'Each pair uses the same matrix. Global attention occurs at blocks 3, 7, …, 63. The dashed line marks the HTSR prediction.',11.6,sub)
    for ext in ['png','pdf']:
        fig.savefig(dest.with_suffix('.'+ext),dpi=180,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    p=Path(__file__).resolve().parent/'results'
    draw(pd.read_csv(p/'fits.csv',float_precision='round_trip'),pd.read_csv(p/'summary.csv',float_precision='round_trip'),p/'Amazon_Ergo')
