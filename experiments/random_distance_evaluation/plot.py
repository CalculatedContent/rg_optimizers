#!/usr/bin/env python3
"""Build a figure atlas, PNGs and matrix-level summaries.

python plot.py --input combined.csv --out figures [--qkv qkv.csv]

Requires numpy, pandas, scipy and matplotlib. Rows must be original matrices,
with shuffle replicates already reduced to one distance per matrix. The input
is never modified. No random subsampling, external fonts or network required.
"""
import argparse
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator

INK = '#142F45'
MUTED = '#496273'
RULE = '#D5E0E5'
TEAL = '#006D68'
COLORS = ['#1365A8','#C35220','#008678','#9151A6','#9A7205','#CB426D',
          '#447A2F','#414393','#887563','#247E98','#B83135','#51677A']
NAMES = {'pareto':'Haar frames', 'localized':'Diagonal', 'gaussian':'Gaussian',
         'student':'Student t (2.5 df)', 'mixture':'Gaussian bulk + Pareto tail'}
SYN = dict(zip(NAMES, COLORS))
LABEL = dict(m='Short dimension M', q='Aspect ratio Q = N/M',
             alpha='Slope MP α', alpha_mle='WWFit α', target='Planted α',
             distance='Distance', baseline='Shuffle baseline', excess='Excess distance',
             tail='Posterior tail fraction k/M')
STYLE = {'font.family':'DejaVu Sans', 'font.size':10, 'text.color':INK,
         'axes.labelcolor':INK, 'axes.labelsize':11, 'axes.labelpad':7,
         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':RULE,
         'axes.axisbelow':True, 'axes.grid':True, 'axes.grid.axis':'y',
         'grid.color':'#E2E9ED', 'grid.linewidth':.78,
         'xtick.color':MUTED, 'ytick.color':MUTED, 'xtick.labelsize':9,
         'ytick.labelsize':9, 'xtick.major.size':0,'ytick.major.size':0,
         'xtick.major.pad':6,'ytick.major.pad':6,'legend.frameon':False,
         'pdf.fonttype':42,'ps.fonttype':42, 'savefig.facecolor':'white',
         'axes.formatter.useoffset':False}

def role(layer):
    s = re.sub(r'(?i)[./_]weight$', '', str(layer))
    s = re.sub(r'(?i)^(?:module\.|model\.|transformer\.)+', '', s)
    s = re.sub(r'(?i)^(?:blocks?|layers?|l|h)[._/]?\d+[._/]+', '', s)
    return s or str(layer)

def load(path):
    d = pd.read_csv(path, dtype={'id':str, 'checkpoint':str, 'layer':str},
                    low_memory=False)
    need = ['id','source','family','m','n','q','distance','alpha','ok']
    if missing := sorted(set(need)-set(d.columns)):
        raise ValueError(f'Missing columns: {missing}')
    if d.empty or d.id.isna().any() or d.id.duplicated().any():
        raise ValueError('A nonempty file with one unique id per original matrix is required.')
    for key in ('family','source','layer','checkpoint'):
        if key not in d:
            d[key] = ''
        d[key] = d[key].fillna('').astype(str).str.strip()
    for key in ('m','n','q','target','alpha','alpha_mle','k','distance','distance_sd',
                'baseline','excess','shuffles'):
        if key not in d:
            d[key] = np.nan
        d[key] = pd.to_numeric(d[key],errors='coerce').replace([np.inf,-np.inf],np.nan)
    d['alpha'] = d.alpha.where(d.ok.astype(str).str.lower().isin(('1','1.0','true')))
    d['tail'] = d.k / d.m.where(d.m>0)
    d['excess'] = d.excess.fillna(d.distance-d.baseline)
    d['role'] = d.layer.map(role)
    return d

def rho(d,x='alpha',y='distance'):
    p = d[[x,y]].dropna()
    if len(p)<3 or p[x].nunique()<2 or p[y].nunique()<2:
        return np.nan
    return float(spearmanr(p[x],p[y]).statistic)

def stat(d,x='alpha',y='distance'):
    r = rho(d,x,y)
    t = '—' if pd.isna(r) else f'{r:+.2f}'.replace('-', '−')
    return f'ρ = {t}    n = {len(d[[x,y]].dropna()):,}'

def export(d,out,prefix=""):
    """Report pooled and stratified summaries. No pseudo-replication or p-values."""
    syn = d[d.source=='synthetic']
    real = d[d.source=='real']
    metrics = ['distance','baseline','excess','alpha','alpha_mle','tail','distance_sd']
    bins = [('source',d,['source']), ('family',d,['source','family']),
            ('size',d,['source','family','m']), ('aspect',d,['source','family','q']),
            ('shape',d,['source','family','m','q']),
            ('target',syn,['source','family','target']),
            ('cell',syn,['source','family','m','q','target']),
            ('role',real,['source','family','role']),
            ('layer',real,['source','family','layer']),
            ('checkpoint',real,['source','family','checkpoint'])]
    sums, trends = [], []
    for scope, data, keys in bins:
        if data.empty:
            continue
        g = data.groupby(keys,dropna=False,observed=True)
        summary = pd.concat([g.size().rename('matrices'), g.alpha.count().rename('slope_available'),
            g.distance.count().rename('distance_available'),g.shuffles.sum(min_count=1).rename('shuffles_total'),
            g[metrics].mean().add_suffix('_mean'), g[metrics].median().add_suffix('_median'),
            g[metrics].quantile(.25).add_suffix('_p25'),g[metrics].quantile(.75).add_suffix('_p75')],axis=1)
        summary.insert(0,'scope',scope)
        sums.append(summary.reset_index())
        if scope=='cell':
            continue
        # Vectorized Spearman via average ranks on pairwise-complete cases.
        for x in ('alpha','alpha_mle','target','m','q','tail'):
            if x in keys or not data[x].notna().any():
                continue
            for y in ('distance','excess'):
                a=data[keys+[x,y]].dropna(subset=[x,y]).copy()
                if a.empty:
                    continue
                rank=a.groupby(keys,dropna=False,observed=True)[[x,y]].rank()
                z=rank-(rank.groupby([a[k] for k in keys],dropna=False,observed=True).transform('mean'))
                a['xy'],a['xx'],a['yy']=z[x]*z[y],z[x]**2,z[y]**2
                ag=a.groupby(keys,dropna=False,observed=True)
                s=ag[['xx','xy','yy']].sum()
                r=(s.xy/np.sqrt(s.xx*s.yy)).where(ag.size()>=3)
                trends.append(pd.DataFrame({'scope':scope,'x':x,'y':y,'n':ag.size(),'spearman':r}).reset_index())
    for filename, rows in [('summaries',sums),('trends',trends)]:
        if rows:
            t=pd.concat(rows,ignore_index=True)
            cols=[c for c in ('scope','source','family','m','q','target','checkpoint','role','layer') if c in t]
            t[cols+[c for c in t if c not in cols]].to_csv(out/(prefix+filename+'.csv'),index=False,float_format='%.10g')

def choose(vals,n):
    vals = sorted(set(v for v in vals if pd.notna(v)))
    if len(vals)<=n:
        return vals
    return [vals[i] for i in np.round(np.linspace(0,len(vals)-1,n)).astype(int)]

def fmt(v):
    return f'{v:g}'

def short(s,n=25):
    s=str(s).replace('_',' ')
    return s if len(s)<=n else s[:n-1]+'…'

def ticks(ax,values,log=False,limit=6):
    vals = np.array(sorted(set(v for v in values if pd.notna(v))),dtype=float)
    if not len(vals):
        return
    if log and vals.min()>0 and len(vals)>1:
        ax.set_xscale('log')
        z=np.log(vals)
    else:
        z=vals
    chosen = [0]
    if len(z)>1:
        sep=(z[-1]-z[0])/(limit+1)
        for i in range(1,len(z)-1):
            if z[i]-z[chosen[-1]]>=sep and z[-1]-z[i]>=sep:
                chosen.append(i)
        chosen.append(len(z)-1)
    ax.set_xticks(vals[chosen],[fmt(v) for v in vals[chosen]])
    ax.xaxis.set_minor_locator(NullLocator())

def xscale(ax,p,x,small=False):
    if p.empty:
        return
    if x=='target' and p[x].nunique() <= 8:
        vals=sorted(set(p[x]))
        ax.set_xticks(vals, [fmt(v) for v in vals])
    elif x in ('target','q','m'):
        ticks(ax,p[x],x in ('m','q'),4 if small else 8)
    elif x in ('alpha','alpha_mle') and p[x].min()>0 and p[x].max()/p[x].min()>5:
        ax.set_xscale('log')
        ax.set_xlabel(LABEL[x]+' (log scale)')
        lo,hi=p[x].min(),p[x].max()
        decade=np.arange(np.floor(np.log10(lo)),np.ceil(np.log10(hi))+1)
        vals=np.outer(10.**decade,[1,1.5,2,3,5,7]).ravel()
        ticks(ax,vals[(vals>=lo*.96)&(vals<=hi*1.03)],True,4 if small else 7)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5 if small else 7))

def ylims(a,y='distance'):
    a=np.asarray(a,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):
        return (0,1)
    lo,hi=min(0,a.min()),max(0,a.max())
    r=max(hi-lo,1e-6)
    return (lo-.06*r if lo<0 else 0, hi+.075*r)

def axes(ax,title,x,y,caption='',small=False):
    ax.text(0,1.044,title,transform=ax.transAxes,weight='bold',size=10 if small else 12,va='bottom')
    ax.text(1,1.044,caption,transform=ax.transAxes,size=8.5 if small else 9.5,
            color=MUTED,va='bottom',ha='right')
    ax.set_xlabel(LABEL.get(x,x))
    ax.set_ylabel(LABEL.get(y,y))
    ax.yaxis.set_major_locator(MaxNLocator(5 if small else 7))
    if y=='excess':
        ax.axhline(0,lw=1,color=INK,zorder=1)
    ax.margins(x=.055)

def empty(ax):
    ax.text(.5,.5,'No eligible observations',color=MUTED,transform=ax.transAxes,ha='center')
    ax.set_xticks([])
    ax.set_yticks([])

def scatter(ax,d,title,x='alpha',y='distance',c='family',pal=None,small=False,limits=None):
    p=d.dropna(subset=[x,y])
    axes(ax,title,x,y,stat(d,x,y),small)
    if p.empty:
        empty(ax)
        return
    color=p[c].map(pal).fillna(MUTED) if pal else TEAL
    ax.scatter(p[x],p[y],s=12 if len(p)>400 else 21,alpha=.58 if len(p)>120 else .78,
               color=color,linewidths=.18,edgecolors='white',rasterized=len(p)>5000)
    xscale(ax,p,x,small)
    ax.set_ylim(limits or ylims(p[y]))

def colorlist(values):
    cmap=mpl.colormaps['viridis']
    return {k:cmap(z) for k,z in zip(values,np.linspace(.08,.84,len(values)))}

class Atlas:
    def __init__(self,pdf,out,dpi):
        self.pdf,self.out,self.dpi=pdf,out,dpi
        self.i=0

    def start(self,section,title,subtitle,rows=1,cols=2,legend=None,left=.092,bottom=.245,top=None):
        self.i+=1
        fig=plt.figure(figsize=(12,7.7))
        self.fig=fig
        fig.text(.055,.941,'RANDOMIZATION DISTANCE     /     '+section.upper(),size=9,
                 weight='bold',color=TEAL)
        fig.text(.945,.941,f'{self.i:02d}',size=10,weight='bold',color=TEAL,ha='right')
        fig.text(.053,.863,title,weight='bold',size=23)
        fig.text(.055,.813,subtitle,color=MUTED,size=11)
        if legend:
            self.legend(legend)
        grid=fig.subplots(rows,cols,squeeze=False)
        fig.subplots_adjust(left=left,right=.947,top=top or (.675 if legend else .716),
                           bottom=bottom,wspace=.31 if cols<=2 else .38,hspace=.71)
        return grid.ravel()

    def legend(self,legend):
        items=[Line2D([],[],color=c,marker='o',lw=0,ms=7,label=k) for k,c in legend]
        self.fig.legend(handles=items,loc='center',bbox_to_anchor=(.5,.757),
                        ncol=len(items),fontsize=9.6,handletextpad=.25,
                        borderaxespad=0,columnspacing=1.5)

    def finish(self,slug,note,note2=''):
        fig=self.fig
        fig.add_artist(Line2D([.055,.945],[.135,.135],lw=.85,color=RULE,transform=fig.transFigure))
        fig.text(.055,.097,note,size=9.5,color=INK)
        fig.text(.055,.065,note2,size=9.5,color=MUTED)
        fig.text(.055,.023,'Distance = √JS between ordered, normalized spectral weights (natural logarithms).    '
                 'ρ = Spearman rank correlation.    n counts original matrices.',size=8,color=MUTED)
        self.pdf.savefig(fig)
        fig.savefig(self.out/f'{self.i:02d}_{slug}.png',dpi=self.dpi)
        plt.close(fig)

def family_key(pal):
    return [(NAMES.get(f,famname(f)),v) for f,v in pal.items()]

def overview(book,syn,real):
    planted=syn[syn.family.isin(['pareto','localized'])]
    cols=[]
    if len(planted):
        cols.append(('Haar frames',planted[planted.family=='pareto'],SYN))
        cols.append(('Diagonal',planted[planted.family=='localized'],SYN))
    if len(real):
        cols.append(('Model weights',real,None))
    cols=[c for c in cols if len(c[1])]
    if not cols:
        cols=[('Controls',syn,SYN)]
    count=sum(len(d) for _,d,_ in cols)
    eligible=sum(len(d[['alpha','distance']].dropna()) for _,d,_ in cols)
    axs=book.start('Overview','Randomization distance and the fitted exponent',
        f'{eligible:,} of {count:,} matrices in these groups have both a usable Slope MP fit and a distance. Each point represents one matrix.',
        cols=len(cols),top=.704)
    lim=ylims(pd.concat([d.loc[d.alpha.notna(),'distance'] for _,d,_ in cols]))
    for ax,(name,data,pal) in zip(axs,cols):
        scatter(ax,data,name,pal=pal,small=len(cols)==3,limits=lim)
    note='Haar and diagonal matrices share the same prescribed spectrum at fixed M and planted α. Their singular vectors differ.' if len(planted) else 'The horizontal axis shows the fitted spectral density exponent. Larger distances indicate greater change after shuffling.'
    book.finish('overview',note,'The vertical scale is shared. Each distance averages entry shuffles of one matrix. Correlations describe the plotted samples.')

def fixed_value(p,k):
    other='m' if k=='q' else 'q'
    z=p.groupby(k).agg(levels=(other,'nunique'),targets=('target','nunique'),count=('id','size'))
    z['score']=z.levels*z.targets
    return z.sort_values(['score','count'],ascending=False,kind='stable').index[0]

def sweep(book,p,var,x):
    const='m' if var=='q' else 'q'
    v=fixed_value(p,const)
    a=p[p[const]==v]
    classes=choose(a[var],9 if var=='q' else 6)
    a=a[a[var].isin(classes)]
    pal=colorlist(classes)
    legend=[(f'{var.upper()} = {fmt(key)}',color) for key,color in pal.items()]
    word={'q':'aspect ratio','m':'matrix size'}[var]
    desc=f'{const.upper()} = {fmt(v)} throughout. '
    families=[fam for fam in ('pareto','localized') if fam in set(a.family)]
    if x=='alpha':
        desc+='Points show individual matrices with a usable Slope MP fit.'
        title=f'Fitted α by {word}'
    elif x=='target':
        desc+='Points show mean distances at each planted exponent.'
        title=f'Planted α by {word}'
    bookaxes=book.start('Controlled sweeps',title,desc,cols=len(families),legend=legend)
    lim=ylims(a.distance)
    for ax,fam in zip(bookaxes,families):
        z=a[a.family==fam]
        if x=='alpha':
            scatter(ax,z,NAMES[fam],x=x,c=var,pal=pal,limits=lim)
            continue
        axes(ax,NAMES[fam],x,'distance',stat(z,x))
        for val,g in z.groupby(var):
            means=g.groupby(x).distance.agg(['mean','min','max']).dropna()
            ax.vlines(means.index,means['min'],means['max'],lw=.95,color=pal[val],alpha=.68)
            ax.plot(means.index,means['mean'],color=pal[val],lw=1.9,marker='o',ms=5.7,mec='white',mew=.55)
        xscale(ax,a,x)
        ax.set_ylim(lim)
    note='Larger M means a larger short dimension. Q = N/M uses the long dimension N.' if var=='m' else 'Q = N/M increases as matrices become more rectangular. Q = 1 denotes a square matrix.'
    note2='Rank correlations pool the displayed colors. Points with identical estimates and distances can coincide.' if x=='alpha' else 'Vertical lines span the observed matrix means within each cell. Rank correlations use individual matrices across the displayed colors.'
    book.finish(f'{x}_by_{var}',note,note2)

def size_or_q(book,p,x):
    const='q' if x=='m' else 'm'
    v=fixed_value(p,const)
    a=p[p[const]==v]
    classes=choose(a.target,8)
    a=a[a.target.isin(classes)]
    pal=colorlist(classes)
    families=[fam for fam in ('pareto','localized') if fam in set(a.family)]
    word='short dimension M' if x=='m' else 'aspect ratio Q'
    axs=book.start('Controlled sweeps',f'Distance across the {word}',
            f'{const.upper()} = {fmt(v)} throughout. Colors distinguish the prescribed spectral density exponents.',
            cols=len(families),legend=[('α = '+fmt(t),c) for t,c in pal.items()])
    for ax,f in zip(axs,families):
        z=a[a.family==f]
        axes(ax,NAMES[f],x,'distance')
        for t,g in z.groupby('target'):
            b=g.groupby(x).distance.mean()
            ax.plot(b.index,b.values,marker='o',ms=6,lw=2,color=pal[t],mec='white',mew=.6)
        xscale(ax,a,x)
        ax.set_ylim(ylims(a.distance))
    book.finish('distance_by_'+x,'Each marker averages matrix distances at the indicated dimension and planted α. Lines connect measured settings.',
                'The horizontal axis uses a logarithmic scale when multiple settings are available. M is the shorter dimension and N is the longer one.')

def paired(book,p):
    keys=['m','q','target']
    a=p.groupby(keys+['family']).distance.mean().unstack('family')
    if not {'pareto','localized'}.issubset(a.columns):
        return
    a=a.dropna(subset=['pareto','localized']).reset_index()
    if a.empty:
        return
    a['difference']=a.pareto-a.localized
    a.to_csv(book.out/'matched_cells.csv',index=False,float_format='%.10g')
    pal=colorlist(sorted(a.target.unique()))
    axs=book.start('Matched spectra','Same spectrum, different singular vectors',
            f'{len(a):,} shared settings of M, Q and planted α. Each point pairs two cell means.',
            legend=[('α = '+fmt(t),pal[t]) for t in pal] if len(pal)<=9 else None)
    ax,bx=axs
    lim=ylims(a[['pareto','localized']].values.ravel())
    axes(ax,'Paired distances','Diagonal distance','Haar distance')
    ax.plot(lim,lim,ls='--',lw=1.2,color=MUTED)
    ax.scatter(a.localized,a.pareto,c=a.target.map(pal).tolist(),s=24,alpha=.74,lw=.35,edgecolors='white')
    ax.set(xlim=lim,ylim=lim)
    axes(bx,'Difference within each setting','target','Haar − diagonal')
    bx.axhline(0,lw=1,color=INK)
    for t,g in a.groupby('target'):
        bx.scatter(g.target,g.difference,color=pal[t],s=24,alpha=.55,edgecolors='white',lw=.3)
    v=a.groupby('target').difference.median()
    bx.plot(v.index,v,lw=1.6,color=INK,marker='_',ms=14,mew=2)
    xscale(bx,a,'target')
    bx.set_ylim(ylims(a.difference))
    delta=a.difference.median()
    book.finish('matched_spectra',
            f'Haar distance exceeds diagonal distance in {(a.difference>0).sum():,} of {len(a):,} matched settings. The median paired difference is {delta:+.4f}.',
            'The dashed line marks equality. The dark line connects medians across shared shapes at each planted α. Each shape receives equal weight.')

def controls(book,c):
    if c.empty:
        return
    pal={k:SYN[k] for k in ('gaussian','student') if k in set(c.family)}
    axs=book.start('Controls','How much distance survives a second shuffle?',
        'The baseline compares two shuffled spectra. Excess distance subtracts that baseline from the original-to-shuffle distance.',
        legend=family_key(pal))
    ax,bx=axs
    axes(ax,'Original and shuffled matrices','baseline','distance')
    lim=ylims(c[['baseline','distance']].values.ravel())
    ax.plot(lim,lim,color=MUTED,lw=1.2,ls='--')
    ax.scatter(c.baseline,c.distance,color=c.family.map(pal).tolist(),alpha=.62,s=24,edgecolors='white',lw=.25)
    ax.set(xlim=lim,ylim=lim)
    axes(bx,'Excess by matrix size','m','excess')
    bx.scatter(c.m,c.excess,color=c.family.map(pal).tolist(),alpha=.62,s=24,edgecolors='white',lw=.25)
    xscale(bx,c,'m')
    bx.set_ylim(ylims(c.excess))
    note='       '.join(f'{NAMES[k]}     n = {len(z):,}     median excess = {z.excess.median():+.5f}' for k,z in c.groupby('family'))
    book.finish('controls',note,'Both controls use independent, identically distributed entries. The dashed line marks equal distances. No α fit is required.')

def methods(book,data,title,slug,pal):
    common=data.dropna(subset=['alpha','alpha_mle','distance'])
    if common.empty:
        return
    axs=book.start('Estimator check',title,
             f'{len(common):,} of {len(data):,} matrices have both exponents and a distance. Only these common observations enter either panel.',
             legend=family_key(pal) if pal and len(pal)<=5 else None)
    for ax,x in zip(axs,['alpha','alpha_mle']):
        scatter(ax,common,LABEL[x],x=x,pal=pal if pal and len(pal)<=5 else None)
    book.finish(slug,'The vertical scale and sample are identical across panels. Each method estimates the spectral density exponent from the original matrix.',
                'A numerical estimate alone does not establish a power law. Horizontal scales adapt to the observed exponent ranges.')

def mixture(book,p):
    if p.empty:
        return
    v=fixed_value(p,'q')
    a=p[p.q==v]
    sizes=choose(a.m,6)
    a=a[a.m.isin(sizes)]
    pal=colorlist(sizes)
    ax,bx=book.start('Partial tails','A Pareto tail above a Gaussian bulk',
              f'The upper 20% of modes follow Pareto quantiles joined to the lower 80% of a Gaussian Gram spectrum. Q = {fmt(v)}.',
              legend=[('M = '+fmt(m),pal[m]) for m in sizes])
    axes(ax,'Planted exponent','target','distance',stat(a,'target'))
    for m,g in a.groupby('m'):
        b=g.groupby('target').distance.mean()
        ax.plot(b.index,b.values,marker='o',ms=6,lw=2,color=pal[m],mec='white',mew=.5)
    xscale(ax,a,'target')
    ax.set_ylim(ylims(a.distance))
    scatter(bx,a,'Fitted exponent',pal=pal,c='m',limits=ylims(a.distance))
    book.finish('mixture',
        'Left markers average matrix distances at fixed M and planted α. Right markers show individual matrices with usable Slope MP estimates.',
        'Both panels use Haar-distributed singular vectors. Rank correlations use individual matrices and pool the displayed sizes.')

REAL_NAMES={'setol':'SETOL','shakespeare_sgdm':'Shakespeare · SGDM','shakespeare_adamw':'Shakespeare · AdamW',
            'shakespeare_muon':'Shakespeare · Muon','fashion':'Fashion-MNIST'}
ROLES={'attn.c_attn':'Attention QKV','attn.c_proj':'Attention out','mlp.c_fc':'MLP in',
       'mlp.c_proj':'MLP out','0':'Layer 0','2':'Layer 2','fc1':'FC1','fc2':'FC2','wte':'Token embedding','wpe':'Position embedding'}
def famname(f):
    return REAL_NAMES.get(f,short(f,21))

def models(book,d,pal):
    fams=list(pal)
    if d.empty:
        return
    legend=[(famname(f),pal[f]) for f in fams] if len(fams)<=5 else None
    if legend:
        ax,bx=book.start('Model weights','Distance before and after baseline correction',
            f'{len(d):,} layer matrices from {len(d[["family","checkpoint"]].drop_duplicates()):,} checkpoints. Each color marks one model family or optimizer.',
            legend=legend)
        scatter(ax,d,'Original distance',pal=pal)
        scatter(bx,d,'Excess distance',pal=pal,y='excess')
        book.finish('model_weights',
            'Excess distance subtracts each matrix’s shuffled-pair baseline. Values near zero indicate changes comparable to reshuffling.',
            'Matrices from the same checkpoint or training run can be dependent. The pooled rank correlations describe this particular collection.')
    for idx in range(0,len(fams),5):
        names=fams[idx:idx+5]
        part=d[d.family.isin(names)]
        ncols=min(3,len(names)+1)
        axs=book.start('Model weights','Separate trends by model family',
            'Colors identify families. Each panel uses its own axis limits to show within-family variation.',
            rows=math.ceil((len(names)+1)/ncols),cols=ncols,bottom=.22,top=.727)
        for ax,name in zip(axs,[None]+names):
            z=part if name is None else part[part.family==name]
            label='Shown families' if name is None else famname(name)
            label=label.replace('Shakespeare · ','')
            scatter(ax,z,label,pal=pal,small=True)
        for ax in axs[len(names)+1:]:
            ax.set_visible(False)
        book.finish('families_'+str(idx//5+1),
            'The AdamW, Muon and SGDM panels refer to Shakespeare models.' if any('shakespeare' in f for f in names) else 'The pooled panel includes all families on this page.',
            'Each plotted layer contributes once to its family correlation. Layers from a shared training run can move together.')
    groups=[]
    for f in fams:
        for role,z in d[d.family==f].groupby('role'):
            groups.append((f,ROLES.get(role,short(role or 'Unknown',19)),z))
    for idx in range(0,len(groups),23):
        items=groups[idx:idx+23]
        ax,bx=book.start('Model weights','Layer roles within each model family',
            'Dots show medians and bars span the middle 50% of matrices. The rank correlation compares fitted α with distance within each row.',
            left=.388,top=.724,bottom=.183)
        ax.set_position([.407,.184,.185,.535])
        bx.set_position([.650,.184,.192,.535])
        for line,x,label in [(ax,'alpha','Slope MP α'),(bx,'distance','Distance')]:
            line.grid(axis='y',visible=False)
            line.grid(axis='x',visible=True)
            line.set_yticks([])
            line.set_ylim(len(items)-.5,-.5)
            line.set_xlim(ylims(pd.concat([z[x] for _,_,z in items])))
            line.xaxis.set_major_locator(MaxNLocator(4))
            line.text(0,1.04,label,transform=line.transAxes,weight='bold',size=10)
        fig=book.fig
        for xpos,label,align in [(.055,'Family','left'),(.208,'Layer role','left'),(.36,'Fits / total','center'),(.911,'ρ','center')]:
            fig.text(xpos,.74,label,size=10,weight='bold',ha=align)
        last=None
        for i,(f,r,z) in enumerate(items):
            y=.719-(i+.5)*.535/len(items)
            col=pal[f]
            if f!=last:
                fig.text(.055,y,famname(f),size=9.2,weight='bold',color=col,va='center')
                if i:
                    h=.719-i*.535/len(items)
                    fig.add_artist(Line2D([.055,.94],[h,h],transform=fig.transFigure,color=RULE,lw=.75))
            last=f
            fig.text(.208,y,r,size=9.1,va='center')
            fig.text(.36,y,f'{len(z[["alpha","distance"]].dropna())} / {len(z)}',size=9,va='center',ha='center',color=MUTED)
            corr=rho(z)
            fig.text(.911,y,'—' if pd.isna(corr) else f'{corr:+.2f}'.replace('-','−'),
                     size=9.3,weight='bold',ha='center',va='center',color=col)
            for line,x in ((ax,'alpha'),(bx,'distance')):
                a=z[x].dropna()
                if a.empty:
                    continue
                lo,mid,hi=np.quantile(a,[.25,.5,.75])
                line.plot([lo,hi],[i,i],lw=2.3,color=col,solid_capstyle='round')
                line.plot(mid,i,marker='o',ms=6.6,mec='white',mew=.7,color=col)
        book.finish('layer_roles_'+str(idx//23+1),
            'Repeated transformer blocks are grouped by layer role. Distance uses all available values. Fits count complete α–distance pairs.',
            'A dash indicates fewer than three pairs or no variation in at least one quantity. Small groups can yield unstable correlations.')

def diagnostics(book,syn):
    z=syn[syn.target.notna()]
    if z.empty:
        return
    pal={f:c for f,c in SYN.items() if f in set(z.family)}
    ax,bx=book.start('Fit diagnostics','Which planted exponents yield usable estimates?',
                      'Each matrix contributes once. The plots pool measured sizes and aspect ratios at the same planted exponent.',
                      legend=family_key(pal))
    axes(ax,'Estimated exponent','target','Median Slope MP α')
    axes(bx,'Usable estimates','target','Share of matrices (%)')
    span=[z.target.min(),z.target.max()]
    ax.plot(span,span,lw=1.1,ls='--',color=MUTED)
    for fam,g in z.groupby('family'):
        grouped=g.groupby('target').alpha
        s=grouped.median()
        pct=100*grouped.count()/grouped.size()
        color=pal.get(fam,MUTED)
        ax.plot(s.index,s,marker='o',lw=1.8,ms=5.8,color=color,mec='white',mew=.6)
        ax.fill_between(s.index,grouped.quantile(.25),grouped.quantile(.75),color=color,alpha=.13)
        bx.plot(pct.index,pct,color=color,marker='o',lw=1.8,ms=5.8,mec='white',mew=.6)
    bx.set_ylim(-3,104)
    bx.set_yticks(np.arange(0,101,20))
    for a in (ax,bx):
        xscale(a,z,'target')
    book.finish('fit_diagnostics',
               'Shading spans the middle 50% of usable estimates. The dashed line shows equality with the planted exponent. Curves may coincide.',
               'The availability flag screens numerical fits. Planted-exponent plots retain matrices without an estimate.')

def split_attention(book,d):
    """Summarize attention submatrices without pooling them with parent weights."""
    d=d.copy()
    d['role']=d.layer.str.extract(r'(?i)(?:^|[._/])([qkv])(?:[._/]weight)?$',expand=False).str.upper()
    if d.role.isna().any():
        raise ValueError('Layer names in --qkv must end in Q, K or V, optionally followed by .weight')
    export(d,book.out,prefix='qkv_')
    pal=dict(zip('QKV',[COLORS[0],COLORS[1],COLORS[2]]))
    legend=[('Queries (Q)',pal['Q']),('Keys (K)',pal['K']),('Values (V)',pal['V'])]
    names=sorted(d.family.unique())
    for first in range(0,len(names),3):
        subset=names[first:first+3]
        part=d[d.family.isin(subset)]
        n=len(part[['alpha','distance']].dropna())
        axs=book.start('Attention projections','Queries, keys and values in Shakespeare models',
            f'{n:,} of {len(part):,} projection matrices have usable fits. These slices are analyzed separately from the full attention matrices.',
            cols=len(subset),legend=legend,bottom=.337,top=.658)
        for ax,name in zip(axs,subset):
            z=part[part.family==name]
            title=famname(name).replace('Shakespeare · ','')
            scatter(ax,z,title,c='role',pal=pal,small=True,limits=ylims(part.distance))
            pos=ax.get_position()
            for j,(k,col) in enumerate(pal.items()):
                x=pos.x0+pos.width*(j+.5)/3
                g=z[z.role==k]
                r=rho(g)
                txt='—' if pd.isna(r) else f'{r:+.2f}'.replace('-','−')
                book.fig.text(x,.197,k+'   '+txt,size=10,weight='bold',color=col,ha='center')
                book.fig.text(x,.162,f'{len(g[["alpha","distance"]].dropna())} / {len(g)}',size=9,
                              color=MUTED,ha='center')
        book.finish('attention_projections_'+str(first//3+1),
            'Each panel pools the three projections for its headline ρ. The values below show ρ within each projection and usable fits / total.',
            'Query, key and value matrices from one attention block share a checkpoint. The correlations describe this sample only.')

def run(data,out,dpi=160,qkv=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    export(data,out)
    s=data[data.source=='synthetic']
    real=data[data.source=='real']
    p=s[s.family.isin(['pareto','localized']) & s.target.notna()]
    c=s[s.family.isin(['gaussian','student'])]
    rpal={f:COLORS[i%len(COLORS)] for i,f in enumerate(sorted(set(real.family)))}
    metadata={'Title':'Randomization distance and the fitted exponent',
              'Subject':'Synthetic spectra and model weights','CreationDate':None,'ModDate':None}
    with mpl.rc_context(STYLE), PdfPages(out/'atlas.pdf',metadata=metadata) as pdf:
        book=Atlas(pdf,out,dpi)
        overview(book,s,real)
        if not p.empty:
            paired(book,p)
            for var in ('m','q'):
                if not p[var].notna().any():
                    continue
                for x in ('target','alpha'):
                    sweep(book,p,var,x)
                size_or_q(book,p,var)
        mixture(book,s[(s.family=='mixture') & s.target.notna()])
        controls(book,c)
        diagnostics(book,s)
        methods(book,s[s.target.notna()],'Two exponent fits on synthetic spectra','synthetic_estimators',
                {f:SYN[f] for f in ['pareto','localized','mixture'] if f in set(s.family)})
        models(book,real,rpal)
        methods(book,real,'Two exponent fits on model weights','model_estimators',
                {f:rpal[f] for f in rpal})
        if qkv is not None and not qkv.empty:
            split_attention(book,qkv)
        extra='' if qkv is None else f' and {len(qkv)} separate attention projections'
        print(f'Wrote {book.i} pages from {len(data)} matrices{extra} to {out}')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=Path('figures'))
    ap.add_argument('--dpi',type=int,default=160,help='PNG resolution')
    ap.add_argument('--qkv',type=Path,help='Optional separate Q/K/V file using the main schema')
    args=ap.parse_args()
    run(load(args.input),args.out,args.dpi,load(args.qkv) if args.qkv else None)
