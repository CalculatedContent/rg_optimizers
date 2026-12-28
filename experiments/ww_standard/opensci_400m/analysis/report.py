"""Build the tables, 3:4 portrait figures and multi-page PDF from measured results."""
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from methods import A,B

ink='#122C3F'
slate='#445D6D'
faint='#D5E0E2'
paper='#FDFCF8'
teal='#00796B'
blue='#215BA6'
red='#B4471B'
ice='#EAF3F1'
gold='#F9E8DA'
gray='#EDF1F0'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'axes.unicode_minus':True,'axes.formatter.useoffset':False})
short={'arithmetic':'Arithmetic','geometric':'Geometric','harmonic':'Harmonic','shifted':'Shifted harmonic','gram':'Gram effective rank','stable':'Stable rank','tail':'k  ·  Arithmetic','sqrt_k':'√k  ·  Arithmetic','sqrt_ratio':'√(k/N)  ·  Arithmetic','confidence':'k/N  ·  Arithmetic','conf_geo':'k/N  ·  Geometric','conf_harm':'k/N  ·  Harmonic','conf_shift':'k/N  ·  Shifted harmonic','pooled':'k  ·  Shifted harmonic','conf_D':'(k/N)(1 − D)  ·  Arithmetic','spectral':'Spectral norm squared','median':'Median','inv_se':'1/σ  ·  Arithmetic','inv_var':'1/σ²  ·  Arithmetic'}

def rf(x):
    return f'{x:+.3f}'.replace('-','−') if np.isfinite(x) else '—'

def kk(t):
    return f'{t/1000:g}k'

def span(steps):
    return kk(steps[0])+'–'+kk(steps[-1])

def text(f,x,y,s,size=10,color=ink,bold=False,ha='left'):
    return f.text(x,1-y,s,va='center',ha=ha,color=color,fontsize=size,
                  fontweight='bold' if bold else 'normal')

def rect(f,x,y,w,h,c):
    f.add_artist(Rectangle((x,1-y-h),w,h,transform=f.transFigure,facecolor=c,edgecolor='none',zorder=-1))

def start(ctx,label,title,description):
    f=plt.figure(figsize=(9,12),facecolor=paper)
    text(f,.057,.041,'WEIGHTWATCHER   /   OPEN-SCI '+ctx.size,10,teal,True)
    text(f,.943,.041,label.upper(),9,slate,True,'right')
    rect(f,.057,.056,.886,.001,faint)
    text(f,.057,.094,title,23,ink,True)
    text(f,.057,.142,description,11.5,slate)
    return f

def save(ctx,pdf,f,n,slug,foot):
    rect(f,.057,.945,.886,.001,faint)
    text(f,.057,.968,foot,8.6,slate)
    text(f,.943,.968,f'{n:02d} / 07',8.6,ink,True,'right')
    pdf.savefig(f)
    f.savefig(ctx.out/(slug+'.jpg'),dpi=210,pil_kwargs={'quality':93,'subsampling':0})
    plt.close(f)

def grid(f,i,title,right,color=teal):
    left=.116+.455*(i%2)
    bot=.65-.170*(i//2)
    width=.363
    height=.105
    ax=f.add_axes([left,bot,width,height],facecolor=paper)
    text(f,left-.03,1-bot-height-.021,title,10.4,ink,True)
    text(f,left+width,1-bot-height-.021,right,10,color,True,'right')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color=faint,linewidth=.8)
    ax.tick_params(length=0,pad=4,labelsize=8.8,colors=slate)
    ax.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
    ax.xaxis.set_major_locator(MaxNLocator(4,min_n_ticks=3))
    return ax

def table(f,y,h,widths,header,rows,accent=(),high=()):
    xx=.057
    widths=np.array(widths)*.886/sum(widths)
    for i,items in enumerate([header]+rows):
        top=y+i*h
        if not i or i-1 in high or not i%2:
            rect(f,xx,top,.886,h,ink if not i else ice if i-1 in high else gray)
        x=xx
        for j,(w,s) in enumerate(zip(widths,items)):
            co='white' if not i else (teal if j in accent[:1] else blue if j in accent else ink)
            size=min(9.7 if i else 9.1, (w*648-10)/max(1,len(s)*.61))
            text(f,x+.009 if j==0 else x+w-.009,top+h*.5,s,size,co,
                 not i or j==0 or j in accent,'left' if j==0 else 'right')
            x+=w
    rect(f,xx,y+(len(rows)+1)*h,.886,.001,faint)

def scatter(ctx,pdf,est,slug,page,z,u,stat,order):
    f=start(ctx,'Within-run comparison',est+'   |   Whole-model α vs. perplexity',
            'Each point is a numbered checkpoint after the first. The x-axis is the shifted harmonic\nmean of α weighted by the fitted tail count k. Each panel uses its own scale.')
    late=ctx.windows['late']
    cuts=ctx.windows['post_first']
    split=cuts[max(1,cuts.index(late[0])//2)]
    groups=[([d for d in cuts if d<split],slate,'o'),([d for d in cuts if split<=d<late[0]],blue,'s'),
            ([d for d in cuts if d>=late[0]],red,'D')]
    for idx,(dates,c,marker) in enumerate(groups):
        text(f,.059+idx*.195,.184,dict(o='●',s='■',D='◆')[marker]+'  '+span(dates),10,c,True)
    text(f,.943,.184,'Median ρ   '+rf(stat.loc[(est,'pooled'),'post_first_median']),11,teal,True,'right')
    rs=u[(u.estimator==est)&(u.method=='pooled')&u.window.eq('post_first')&u.test.eq('available')].set_index('dataset').rho
    for idx,d in enumerate(order):
        a=z[(z.estimator==est)&(z.dataset==d)&(z.method=='pooled')&z.shown].sort_values('step')
        ax=grid(f,idx,d,'ρ  '+rf(rs[d]),teal if rs[d]>=0 else red)
        for dates,color,mark in groups:
            b=a[a.step.isin(dates)]
            ax.scatter(b.alpha,b.ppl,c=color,marker=mark,s=21 if mark!='D' else 25,lw=.55,edgecolors=paper,alpha=.89)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.margins(x=.085,y=.12)
    f.text(.026,.45,'WikiText-2 test perplexity',rotation=90,color=slate,fontsize=11,ha='center',va='center')
    text(f,.51,.908,'Whole-model α',12,ink,True,'center')
    save(ctx,pdf,f,page,slug+'_alpha_vs_PPL','Each ρ is a within-run Spearman correlation. Final releases are separate. Lower test perplexity is better.')

def curves(ctx,pdf,est,slug,page,z,stat):
    f=start(ctx,'Training checkpoints',est+'   |   How the averages move',
            'Thin lines show the individual datasets. The thick line shows their mean at each shared step.\nk counts fitted tail modes and N is the larger matrix dimension.')
    text(f,.059,.184,'━━  Mean across datasets',10,teal,True)
    text(f,.396,.184,'Shaded   '+span(ctx.windows['late']),10,red,True)
    text(f,.943,.184,f'Median ρ over {len(ctx.shared)} steps',10,slate,True,'right')
    x=np.array(ctx.shared)/1000
    late=ctx.windows['late'][0]/1000
    left=ctx.windows['early'][-1]/1000
    pad=(x[-1]-x[0])*.022
    for idx,m in enumerate(['arithmetic','gram','geometric','confidence','conf_geo','conf_harm','conf_shift','pooled']):
        a=z[(z.estimator==est)&z.step.isin(ctx.shared)&z.shown&(z.method==m)].pivot(index='step',columns='dataset',values='alpha')
        rr=stat.loc[(est,m),'shared_median']
        ax=grid(f,idx,short[m],'ρ  '+rf(rr),teal if rr>0 else red)
        ax.axvspan((late+left)/2,x[-1]+pad,fc=gold,zorder=-2)
        ax.plot(x,a.values,color='#97aabb',lw=.87,alpha=.79)
        ax.plot(x,a.mean(axis=1),color=teal,lw=1.8,marker='o',ms=2.4)
        ax.set_xlim(x[0]-pad,x[-1]+pad)
        ax.set_xticks(x[np.rint(np.linspace(0,len(x)-1,5)).astype(int)])
        ax.margins(y=.1)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    f.text(.025,.45,'Whole-model α',rotation=90,color=slate,fontsize=11,ha='center',va='center')
    text(f,.51,.908,'Training step (thousands)',12,ink,True,'center')
    save(ctx,pdf,f,page,slug+'_averages_by_step','Positive ρ means lower α accompanies lower test perplexity. Each panel uses its own α scale.')

def summary(ctx,pdf,stat):
    f=start(ctx,'All methods','Which average tracks perplexity?',
            'α is the mean of the final release values. Train is median ρ within runs after the first save.\nFinal is ρ across releases. A positive ρ means lower α accompanies lower test perplexity.')
    order=['arithmetic','geometric','harmonic','shifted','median','gram','stable','spectral','sqrt_k','tail','pooled','sqrt_ratio','confidence','conf_geo','conf_harm','conf_shift','conf_D','inv_se','inv_var']
    rows=[]
    for m in order:
        row=[short[m]]
        for e in [A,B]:
            if (e,m) in stat.index:
                item=stat.loc[(e,m)]
                row += [f'{item.release_avg:.3f}',rf(item.post_first_median),rf(item.available_release)]
            else:
                row+=['—']*3
        rows.append(row)
    text(f,.488,.191,'Slope-MP',11,teal,True,'center')
    text(f,.795,.191,'MLE',11,blue,True,'center')
    table(f,.207,.030,[178,60,60,60,60,60,60],['Matrix average','α','Train','Final','α','Train','Final'],rows,[2,5],[10,15])
    text(f,.057,.836,'How the highlighted averages work',13,ink,True)
    text(f,.057,.889,'k counts fitted tail modes. The confidence weight k/N divides by the larger matrix dimension N.\nThe shifted harmonic mean averages 1/(α − 1) with these weights, takes the reciprocal, then adds 1.\nOnly MLE reports σ. Each training correlation uses numbered checkpoints and excludes the release.',10.4,slate)
    save(ctx,pdf,f,1,'method_comparison',f'WeightWatcher 0.9.5    /    {ctx.runs} datasets    /    {ctx.count} checkpoints    /    {ctx.expected} matrices per checkpoint    /    WikiText-2 test')

def finals(ctx,pdf,F):
    f=start(ctx,'Release comparison','The final checkpoints',
            'Each training dataset has one released checkpoint. Rows follow test perplexity from low to high.\nEach estimator uses its successful fits, with tied weights counted once.')
    for i,e in enumerate([A,B]):
        top=.2+.35*i
        text(f,.057,top,e+'   /   Whole-model α',14,ink,True)
        a=F[F.estimator==e].pivot(index=['dataset','ppl','valid'],columns='method',values='alpha').reset_index().sort_values('ppl')
        rows=[[j.dataset,f'{j.ppl:.2f}',f'{j.valid}/{ctx.expected}']+[f'{j[k]:.3f}' for k in ['arithmetic','geometric','confidence','conf_geo','conf_shift','pooled']] for _,j in a.iterrows()]
        table(f,top+.024,.031,[108,45,56,50,48,59,55,61,56],['Dataset','PPL','Fits','Arith.','Geo.','k/N · A','k/N · G','k/N · S','k · S'],rows,[8,7])
    text(f,.057,.894,'A = arithmetic, G = geometric, S = shifted harmonic. The first two α columns give each matrix equal weight.\nThe other columns weight by the confidence weight k/N or the fitted tail count k.',10.2,slate)
    save(ctx,pdf,f,2,'final_releases','Lower perplexity is better. All releases use the same 16,384 WikiText-2 test targets.')

def checks(ctx,pdf,u,stat,agg,effects):
    f=start(ctx,'Sensitivity checks','What drives the correlation?',
            'Each row shows the median Spearman correlation within runs and the count of positive runs.\nThe statistic is the shifted harmonic mean of α weighted by the fitted tail count k.')
    items=[('All eligible checkpoints','post_first','available'),('Exclude keys','post_first','no_K'),
           ('Exclude queries','post_first','no_Q'),('Exclude both K and Q','post_first','no_KQ'),
           ('Exclude token matrix','post_first','no_vocab'),('Fixed matrices within each run','post_first','post_fixed'),
           ('Shared steps, '+span(ctx.shared),'shared','available'),('Fixed matrices at shared steps','shared','shared_fixed'),
           ('Earlier steps, '+span(ctx.windows['early']),'early','available'),('Late steps, '+span(ctx.windows['late']),'late','available')]
    rows=[]
    for lab,win,test in items:
        row=[lab]
        for e in (A,B):
            rs=u[(u.estimator==e)&(u.method=='pooled')&u.window.eq(win)&u.test.eq(test)].rho
            row.extend([rf(rs.median()),f'{(rs>0).sum()}/{rs.count()}'])
        rows.append(row)
    table(f,.183,.031,[234,82,71,76,75],['Matrices or time window','Slope-MP ρ','Positive','MLE ρ','Positive'],rows,[1,3],[0,5,7])
    text(f,.057,.559,'Contributions and single-matrix checks',13,ink,True)
    rows=[]
    for e in (A,B):
        st=stat.loc[(e,'pooled')]
        d=agg.loc[(e,'pooled','post_first')]
        xx=ctx.x[ctx.x.estimator.eq(e)]
        rows.append([e,f'{xx.valid.sum():,}/{len(xx):,}',f'{st.release_KQ_weight:.1%}',f'{st.release_KQ_reciprocal:.1%}',f'{int(d.num_positive):,}/{int(d.n):,}'])
    table(f,.583,.031,[94,110,92,104,127],['Estimator','Successful fits','K+Q weight','K+Q share','Positive deletions'],rows)
    text(f,.057,.718,'K+Q weight is the share of tail counts. K+Q share is the fraction of the reciprocal sum. Both are release\naverages. Each deletion removes one matrix identity from one trajectory. Fixed comparisons retain matrix\nidentities that succeeded at every step in the window for both estimators.',10,slate)
    text(f,.057,.78,'Change from '+kk(ctx.windows['early'][-1])+' to '+kk(ctx.shared[-1]),13,ink,True)
    rows=[]
    for e in (A,B):
        eff=effects[effects.estimator.eq(e)&effects.method.eq('pooled')&effects['last'].eq(ctx.shared[-1])]
        rows.append([e]+[rf(eff[k].mean()) for k in ('delta','fits','weights','composition')])
    table(f,.804,.031,[94,110,92,104,127],['Estimator','Mean change','Fit effect','Weight effect','Coverage effect'],rows)
    save(ctx,pdf,f,7,'sensitivity','The change decomposition averages the two orders of updating exponents and weights on matched matrices.')

def build(ctx,z,u,s,agg,effects):
    stat=s.set_index(['estimator','method'])
    F=z[z.release]
    order=F[(F.method=='pooled')&(F.estimator==A)].sort_values('ppl').dataset.tolist()
    with PdfPages(ctx.out/'averages.pdf',metadata={'Title':'Open-Sci '+ctx.size+' | Whole-model α','Author':'Calculated Content'}) as pdf:
        summary(ctx,pdf,stat)
        finals(ctx,pdf,F)
        for i,est in enumerate([A,B]):
            scatter(ctx,pdf,est,est.replace('-','_'),3+i,z,u,stat,order)
        for i,est in enumerate([A,B]):
            curves(ctx,pdf,est,est.replace('-','_'),5+i,z,stat)
        checks(ctx,pdf,u,stat,agg,effects)
    wide=z.pivot(index=['dataset','step','tag','ppl','estimator','valid','expected','shown'],columns='method',values='alpha').reset_index()
    assert len(wide)==2*ctx.count
    names=dict(pooled='k_shifted_harmonic',shifted='shifted_harmonic',confidence='k_over_N_arithmetic',conf_geo='k_over_N_geometric',conf_harm='k_over_N_harmonic',conf_shift='k_over_N_shifted_harmonic',gram='gram_effective_rank',conf_D='k_over_N_times_1_minus_D',tail='k_arithmetic',sqrt_ratio='sqrt_k_over_N',stable='stable_rank',spectral='spectral_norm_squared',shown='training_analysis',valid='successful_fits')
    wide.rename(columns=names).to_csv(ctx.out/'model_alpha.csv',index=False)
    docs=f"""# Whole-model α for Open-Sci {ctx.size}

[Seven-page report](averages.pdf) · [All models and steps](model_alpha.csv) · [All methods](methods_summary.csv) · [Releases](final_releases.csv) · [Single-matrix checks](deletion_summary.csv) · [Changes](decomposition.csv)

{ctx.count} checkpoints across {ctx.runs} training datasets. Each checkpoint has {ctx.expected} native matrices. Matrix estimates use only successful fits. Each first available numbered checkpoint is omitted from the correlations and plots. The released weights are compared separately by release tag. There are {len(ctx.shared)} shared post-first numbered steps spanning {span(ctx.shared)}. Shared saves are {', '.join(map(kk,ctx.shared))}. The late window ({span(ctx.windows['late'])}) covers the final fifth of training, retaining at least three observations on either side. Lines join observations only. No missing step enters the analysis.

![Mean alpha comparison](method_comparison.jpg)

![Released weights](final_releases.jpg)

## Slope-MP

![Slope-MP alpha over time](Slope_MP_averages_by_step.jpg)

![Slope-MP alpha and perplexity](Slope_MP_alpha_vs_PPL.jpg)

## MLE

![MLE alpha over time](MLE_averages_by_step.jpg)

![MLE alpha and perplexity](MLE_alpha_vs_PPL.jpg)

## Sensitivity

![Changes in matched samples and ablations](sensitivity.jpg)

A positive Spearman ρ means smaller α tends to accompany lower test perplexity. The training statistic is the median within-run ρ. Final ρ compares released weights across datasets. These descriptive comparisons do not measure causal effects. Checkpoints from a single training run are dependent.

k is the recorded tail count and N is the larger matrix dimension. The confidence weight k/N measures support for a fitted tail. Only MLE reports the standard error σ. The shifted harmonic mean is one plus the reciprocal of the weighted mean of 1/(α−1). D is the fit distance. The 1−D factor is a heuristic. Effective rank uses entropy of normalized squared singular values. No method fits its weights to test perplexity.

[Included steps](included_steps.csv) · [Within runs](within.csv.gz) · [Across datasets](across.csv.gz) · [All estimates and weights](all_averages.csv.gz) · [Coverage and ablations](sensitivity.csv.gz) · [All single-matrix deletions](drop_one.csv.gz)
"""
    (ctx.out/'README.md').write_text(docs,encoding='utf-8')
