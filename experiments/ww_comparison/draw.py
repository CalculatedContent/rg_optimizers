"""Rebuild the figures and printable report from the CSV summaries."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as Cmap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,MaxNLocator,NullLocator
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd,numpy as np
import textwrap
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':11,'axes.linewidth':.6})
ink='#142f48';txt='#425b70';blue='#1e61ac';teal='#007e77';red='#ba491f';orange='#bd5319';wht='#ffffff';line='#d7e2ea';mist='#edf4f7';night='#163b58'
mpl.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':line,'xtick.color':txt,'ytick.color':txt})
cmap=Cmap.from_list('change',['#ae3d1f','#f7d8c5','#f6f7f8','#b6dfd8','#00746e'])
cmap2=Cmap.from_list('fraction',['#f3f6fa','#bcd8f0','#226194'])
def read(f):return pd.read_csv(f,float_precision='round_trip')
L=read('KQ_layers.csv')
T=read('KQ_tail.csv')
B=read('KQ_robustness.csv')
A=read('KQ_averages.csv')
D=read('by_layer.csv.gz')
V=read('pooled_checkpoints.csv')
P=read('points.csv.gz')
R=read('means_by_run.csv')
W=read('weighted_distances.csv')
Y=read('long_sensitivity.csv')
E=['slope_mp','mle']
en={'slope_mp':'Slope-MP','mle':'MLE'}
coh=[f for f in ['Pico','Pythia','Gemstones','Ettin','SmolLM2','OpenELM','Hubble','OLMo','DataDecide','Gemstones LR'] if f in L.cohort.unique()]
main=[f for f in coh if f!='Gemstones LR']
assert set(coh)==set(L.cohort)
runs=D.run.nunique()
saves=D.uid.nunique()
mn=['Arithmetic','Tail k/N','Tail k/M','Root tail','Inverse KS','Regularized KS','Confidence + tail','Confidence x k/N','Confidence x sqrt k','Precision proxy','Effective rank','Relative rank','Root rank','Confidence x rank','ERWAM','RG geometric','Shifted geometric','Tail geometric','Harmonic','Shifted harmonic']
pretty=['Arithmetic','Tail k/N','Tail k/M','Root tail','Inverse KS','Regularized KS','Confidence × k/M','Confidence × k/N','Confidence × √k','Precision proxy','Effective rank','Relative rank','Root rank','Confidence × rank','Shakespeare ERWAM','RG geometric','Shifted geometric','Tail geometric','Harmonic','Shifted harmonic']
assert set(mn)==set(A.method)
pdf=PdfPages('KQ_study.pdf',metadata={'Title':'Do key and query exponents approach 2?','Author':'WeightWatcher analysis'})
npage=0
def page(group,title,sub,h=9.6):
    global npage
    npage+=1
    fig=plt.figure(figsize=(12,h),facecolor='white')
    fig.text(.045,1-.38/h,'WEIGHTWATCHER     /     '+group.upper().split('•    ')[-1],color=teal,fontsize=10,weight='bold')
    fig.text(.955,1-.38/h,f'{npage:02}',ha='right',color=txt,fontsize=10)
    fig.text(.043,1-.87/h,title,fontsize=22,weight='bold',color=ink)
    fig.text(.045,1-1.20/h,sub,fontsize=11.4,color=txt)
    return fig
def write(fig,name=None):
    if name:fig.savefig(name+'.png',dpi=154,facecolor='white')
    pdf.savefig(fig)
    plt.close(fig)
def note(fig,y,s,bold=False,size=10.5):
    fig.text(.046,y,s,color=ink if bold else txt,fontsize=size,weight='bold' if bold else 'normal',va='center')
def label(fig,x,y,s):
    fig.text(x,y,s,weight='bold',fontsize=12.4,color=ink,ha='left')
def clean(ax):
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',color=line,lw=.7,zorder=-5)
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=5,labelsize=10)
def show(x):
    if not np.isfinite(x):return '–'
    if abs(x)<.005:return '0.00'
    return f'{x:+.2f}'.replace('-','−')
def heat(fig,bb,v,rr,cc,kind='corr',fs=10,gap=(),rowsep=(),small=10):
    v=np.array(v,dtype=float)
    ax=fig.add_axes(bb)
    n,m=v.shape
    ax.set_xlim(-.5,m-.5);ax.set_ylim(n-.5,-.5)
    for i in range(n):
        for j in range(m):
            x=v[i,j]
            col=cmap((x+1)/2) if kind=='corr' else cmap2(x)
            if np.isnan(x):col=mist
            ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=col,ec='white',lw=1.5))
            word=show(x) if kind=='corr' else (f'{x:.0%}' if np.isfinite(x) else '–')
            ax.text(j,i,word,ha='center',va='center',fontsize=fs,color='white' if (abs(x)>.75 if kind=='corr' else x>.73) else ink,weight='bold' if abs(x)>.5 else 'normal')
    for j in gap:ax.axvline(j-.5,c='white',lw=5)
    for i in rowsep:ax.axhline(i-.5,c='white',lw=5)
    ax.set_xticks(range(m),cc,fontsize=small,color=ink)
    ax.set_yticks(range(n),rr,fontsize=fs,color=ink)
    ax.tick_params(length=0,pad=7)
    ax.xaxis.tick_top();ax.spines[:].set_visible(False)
    return ax
def layer(f,e,r,x):return L[(L.cohort==f)&(L.estimator==e)&(L.role==r)][x].iloc[0]
def agg(f,e,r,x,met='Tail k/N'):return A[(A.cohort==f)&(A.estimator==e)&(A.role==r)&(A.method==met)][x].iloc[0]
def hrows(f):return f+'  ·  '+str(int(layer(f,E[0],'K','runs')))
def legend(fig,x,y,labels,cols,space=.18):
    for i,(s,c) in enumerate(zip(labels,cols)):
        fig.text(x+space*i,y,'●',ha='left',color=c,fontsize=12)
        fig.text(x+.020+space*i,y,s,ha='left',color=ink,fontsize=10.6)
def first():
    fig=page('01    •    Layer evidence','Do key and query exponents approach 2?',f'{saves:,} trained checkpoints across {runs} runs. Positive Spearman ρ means closer to 2 as perplexity improves.',8.5)
    n=len(coh)
    label(fig,.211,.785,'A   Individual layers')
    label(fig,.528,.785,'B   Pooled mean')
    label(fig,.719,.785,'C   Time near 2')
    rows=[hrows(f) for f in coh]
    t=np.array([[layer(f,e,r,'rho_distance') for e in E for r in ['K','Q']] for f in coh])
    m=np.array([[agg(f,e,'KQ','rho_distance') for e in E] for f in coh])
    p=np.array([[layer(f,'slope_mp',r,'frac_near_02') for r in ['K','Q']]+[layer(f,'slope_mp',r,'consistent') for r in ['K','Q']] for f in coh])
    cols=['Slope-MP\nK','Slope-MP\nQ','MLE\nK','MLE\nQ']
    heat(fig,[.210,.218,.294,.49],t,rows,cols,fs=10.7,gap=(2,),rowsep=(n-1,))
    heat(fig,[.526,.218,.17,.49],m,['']*n,['Slope-MP\nK + Q','MLE\nK + Q'],fs=10.7,rowsep=(n-1,))
    heat(fig,[.718,.218,.241,.49],p,['']*n,['Near\nK','Near\nQ','Stay\nK','Stay\nQ'],kind='frac',gap=(2,),fs=10.5,rowsep=(n-1,))
    note(fig,.171,'A   Median layer ρ between |α − 2| and perplexity on matched fits. B   Same test after weighting K + Q by k/N.',True,10.2)
    note(fig,.126,'C   Slope-MP only. Near is the average share of valid checkpoints within 1.8–2.2 per layer. Stay is the share of')
    note(fig,.094,'layers in that band on at least 80% of valid checkpoints. The band and persistence cutoff are descriptive choices.')
    note(fig,.045,'Rows show medians across runs. Counts follow family names. Gemstones LR denotes the reduced-rate controls.',size=10)
    write(fig,'KQ_layers')
def example():
    f=page('02    •    A closer look','How Pythia-31M gets a mean α near 2','Slope-MP at step 142,000, the lowest observed WikiText-2 test perplexity (65.21). Only 1 of 12 fits is in 1.8–2.2.',9.1)
    d=D[(D.run=='pythia-31m')&(D.estimator=='slope_mp')&(D.step==142000)]
    z=V[(V.run=='pythia-31m')&(V.estimator=='slope_mp')].sort_values('step')
    assert len(d)==12 and d.alpha.between(1.8,2.2).sum()==1
    ax=f.add_axes([.091,.545,.855,.235])
    ax.axhspan(1.8,2.2,color='#e4f3ef',lw=0);ax.axhline(2,ls=(0,(5,3)),lw=1.3,color='#384656')
    for j,r in enumerate(['K','Q']):
        u=d[d.role==r];x=u.block.values+(-.135 if j==0 else .135);y=u.alpha.values
        col=[blue,orange][j];ax.vlines(x,2,y,color=col,lw=2.1);ax.scatter(x,y,c=col,s=63,zorder=5,edgecolors='white',lw=.8)
        for xx,yy in zip(x,y):ax.text(xx,yy+(.102 if yy>2 else -.102),f'{yy:.2f}',color=col,ha='center',va='center',fontsize=10.4,weight='bold')
    ax.set_xticks(range(6),[f'Block {i}' for i in range(6)]);ax.set_ylabel('Layer α');ax.set_ylim(1.18,3.24);ax.set_yticks([1.5,2,2.5,3]);clean(ax)
    label(f,.09,.82,'A   Individual fits at the best checkpoint')
    legend(f,.712,.82,['Keys','Queries'],[blue,orange],.108)
    label(f,.09,.45,'B   Tail-weighted distances across training')
    legend(f,.55,.45,['Distance of mean','Mean of distances'],[teal,orange],.197)
    ax=f.add_axes([.091,.215,.855,.195]);clean(ax)
    u=z[z.step>=10000]
    for q,c in [('abs_mean',teal),('mean_abs',orange)]:
        ax.plot(u.step/1000,u[q],lw=1.7,color=c)
        ax.scatter(u.step/1000,u[q],s=8,c=c)
    ax.set_xlim(8,146);ax.set_ylim(0,.64);ax.set_xticks([10,30,50,70,90,110,130,143]);ax.set_ylabel('Distance to 2');ax.set_xlabel('Training step (thousands)  •  detail from 10k onward',labelpad=7)
    note(f,.108,'Across 151 usable checkpoints, ρ with perplexity is +0.870 for |mean α − 2| and −0.322 for mean |α − 2|.',True)
    note(f,.066,'At the best checkpoint these two distances are 0.052 and 0.481. With confidence × k/M, they are 0.002 and 0.476.')
    note(f,.032,'Weights are identical within each comparison. All 15 arithmetic rules give negative ρ for the mean of distances.',size=10.1)
    write(f,'Pythia_cancellation')
first()
example()

def plotmeans():
    f=page('Averaging rules','How the average depends on the weights','Mean α for K + Q against perplexity. Each dot is one measured checkpoint. Lower perplexity is to the left.',12.7)
    es=['Tail k/N','Confidence + tail','Effective rank','ERWAM']
    cols=[teal,'#9656a3',red,blue]
    legend(f,.09,.873,['Tail k/N','Confidence × k/M','Effective rank','Shakespeare ERWAM'],cols,.222)
    data=P[(P.role=='KQ') & P.method.isin(es)]
    sub=[('Pico-65M','Pico 65M',[50,100,200,400,800]),('pythia-31m','Pythia 31M   ·   from step 10k',[66,70,74,78,82]),('Gemstone-384x13','Gemstone 384×13',[40,60,90,140]),('ettin-decoder-68m','Ettin 68M',[44,48,52,56,60]),('DataDecide-c4-150M / small-aux-3','DataDecide C4 150M   ·   aux 3',[35,45,60,85])]
    for i,(run,name,ticks) in enumerate(sub):
        d=data[data.run==run]
        if i==1:d=d[d.step>=10000]
        for j,e in enumerate(E):
            b=d[d.estimator==e]
            ax=f.add_axes([.093+.468*j,.694-.154*i,.39,.111])
            clean(ax)
            ax.set_title(name+'    /    '+en[e],loc='left',fontsize=10.6,weight='bold',pad=6)
            for k,m in enumerate(es):
                u=b[b.method==m]
                ax.scatter(u.ppl,u.alpha,s=12 if len(u)>30 else 27,c=cols[k],alpha=.73,edgecolors='none',zorder=4)
            ax.axhline(2,color=night,ls='--',lw=.85)
            if i in (0,2,4):ax.set_xscale('log')
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=.055,y=.1)
            if not j:ax.set_ylabel('Mean α')
            if i==4:ax.set_xlabel('Perplexity',labelpad=4)
    note(f,.025,'Horizontal lines mark α = 2. The Pico, Gemstone and DataDecide panels use logarithmic perplexity axes.',size=10.3)
    write(f,'KQ_trajectories')
def layerplot():
    f=page('Block profiles','Depth changes the result within a single model','Each row is a block and each column is one trained checkpoint in step order. Colors show fitted α relative to 2.',11)
    sub=[('Pico-65M','Pico 65M'),('pythia-31m','Pythia 31M'),('Gemstone-384x13','Gemstone 384×13'),('ettin-decoder-68m','Ettin 68M')]
    cmap3=Cmap.from_list('layers',['#975527','#e9b36f','#fff7e3','#d1e8ee','#579ec1','#193f70'])
    cmap3.set_bad('#b7bdbc')
    for i,(run,name) in enumerate(sub):
        u=D[D.run==run]
        top=.826-i*.185
        label(f,.047,top,name)
        best=u.loc[u.ppl.idxmin(),'step']
        f.text(.955,top,f'{u.step.nunique()} checkpoints     /     Best perplexity at step {best:,}',fontsize=10,ha='right',color=txt)
        for j,(e,r) in enumerate([('slope_mp','K'),('slope_mp','Q'),('mle','K'),('mle','Q')]):
            z=u[(u.estimator==e)&(u.role==r)].pivot(index='block',columns='step',values='alpha')
            ax=f.add_axes([.08+j*.227,top-.143,.191,.103])
            ax.imshow(z,aspect='auto',interpolation='nearest',vmin=1.2,vmax=3.2,cmap=cmap3)
            ax.set_title(en[e]+'   /   '+r,fontsize=10.5,loc='left',pad=5)
            ax.tick_params(length=0,labelsize=8.5)
            ticks=np.unique([0,len(z)//2,len(z)-1])
            ax.set_yticks(ticks,z.index[ticks])
            ax.set_xticks([])
            ax.spines[:].set_visible(False)
            x=z.columns.get_loc(best)
            ax.scatter(x,len(z)-.39,c=ink,marker='^',s=30,clip_on=False)
    cx=f.add_axes([.215,.099,.57,.017])
    mpl.colorbar.ColorbarBase(cx,cmap=cmap3,norm=mpl.colors.Normalize(vmin=1.2,vmax=3.2),orientation='horizontal',extend='both',ticks=[1.2,1.6,2,2.4,2.8,3.2])
    note(f,.033,'Triangles mark minimum perplexity. Gray indicates missing fits. Saturated colors include α outside the scale.',size=10.5)
    write(f,'KQ_blocks')
def methods():
    for e in E:
        f=page('Weight sensitivity',en[e]+'   /   20 ways to average K + Q','Spearman ρ between perplexity and |mean α − 2|. A positive value means the mean gets closer to 2.',10)
        z=A[(A.estimator==e)&(A.role=='KQ')]
        y=B[(B.estimator==e)&(B.role=='KQ')]
        cols=[{'DataDecide':'AI2','Gemstones':'Gems','OpenELM':'Open\nELM','SmolLM2':'Smol\nLM2'}.get(g,g) for g in main]+['All','No\nAI2']
        m=z.pivot(index='method',columns='cohort',values='rho_distance').loc[mn,main].values
        m=np.c_[m,y.pivot(index='method',columns='scope',values='rho_distance').loc[mn,['Main','Without AI2']].values]
        heat(f,[.232,.172,.728,.616],m,pretty,cols,fs=10.3,small=9.6,gap=(len(main),),rowsep=(4,10,15))
        note(f,.123,'Each family contributes its median run correlation. The last two columns use the median across families.',True,10.5)
        note(f,.083,'The five Gemstones learning-rate controls are separate. Rules can coincide for square matrices or equal dimensions.')
        note(f,.046,'Confidence uses inverse KS distance with a 0.02 offset. The precision proxy depends on α itself and favors low fits.')
        write(f,'KQ_methods_'+e)
def region():
    f=page('Distance before or after averaging','How often do the two distance tests agree?','Tail-weighted K + Q by run. The two tests use the same k/N weights and the same valid checkpoints.',10.3)
    for j,e in enumerate(E):
        ax=f.add_axes([.092+j*.462,.498,.389,.308]);clean(ax)
        ax.set_xlim(-1.06,1.06);ax.set_ylim(-1.06,1.06)
        ax.fill_between([-1.06,0],0,1.06,color='#fff3ed',lw=0)
        ax.fill_between([0,1.06],-1.06,0,color='#fff3ed',lw=0)
        ax.axhline(0,lw=1,c=txt);ax.axvline(0,lw=1,c=txt)
        ax.plot([-1,1],[-1,1],':',color='#8d9aaa',lw=1)
        t=T[(T.estimator==e)&(T.cohort!='Gemstones LR')]
        for section in ['DataDecide','Other','Pico','Pythia']:
            b=t[t.cohort==section] if section!='Other' else t[~t.cohort.isin(['DataDecide','Pico','Pythia'])]
            ax.scatter(b.abs_mean_rho,b.mean_abs_rho,c={'Pico':teal,'Pythia':orange,'DataDecide':'#829aae','Other':blue}[section],s=30 if section=='DataDecide' else 58,edgecolors='white',lw=.6,alpha=.85,zorder=5)
        ax.set_xticks([-1,-.5,0,.5,1]);ax.set_yticks([-1,-.5,0,.5,1])
        ax.set_xlabel('ρ for distance of mean',labelpad=6)
        if j==0:ax.set_ylabel('ρ for mean of distances',labelpad=7)
        n=((t.abs_mean_rho*t.mean_abs_rho)<0).sum()
        ax.set_title(f'{en[e]}     /     {n} of {len(t)} opposite signs',loc='left',fontsize=12,weight='bold',pad=9)
    legend(f,.165,.405,['Pico','Pythia','DataDecide','Other main runs'],[teal,orange,'#829aae',blue],.195)
    note(f,.353,'In the shaded lower-right area, the mean moves toward 2 while average layer distance increases.',True)
    note(f,.316,'Each dot represents a single run. DataDecide contributes 60 runs, so the dot counts give it more weight here.')
    label(f,.045,.254,'Why the operations matter')
    note(f,.213,'1    Distance of the mean   |Σ wᵢ αᵢ − 2|   allows layers above and below 2 to offset one another.')
    note(f,.174,'2    Mean of the distances   Σ wᵢ |αᵢ − 2|   measures how far the individual matrices lie from 2.')
    note(f,.115,'Weights sum to 1. Both statistics can change if the tail weights shift or the set of valid fits changes.')
    note(f,.077,'For a direct check, page 1 also tracks each block independently across matched checkpoints.')
    write(f)
plotmeans()
layerplot()
methods()
region()

def checks():
    f=page('Training and evaluation','The measured interval can reverse the sign','All entries are Spearman ρ. The first panel measures layer distance to 2. Panels B and C measure mean α itself.',11.25)
    label(f,.05,.852,'A   Layer distance versus perplexity, before and after dropping the earliest fifth of saves')
    head=['K\nall','K\nlater','Q\nall','Q\nlater']
    v=[[layer(f,e,r,m) for e in E for r in ['K','Q'] for m in ['rho_common','rho_trim']] for f in coh]
    heat(f,[.22,.53,.715,.241],v,coh,head+head,fs=10,gap=(2,4,6),rowsep=(len(coh)-1,))
    for x,txt1 in [(.36,'Slope-MP'),(.727,'MLE')]:label(f,x,.814,txt1)
    label(f,.05,.478,'B   DataDecide 150M extended runs, tail-weighted K + Q')
    v=R[(R.role=='KQ')&(R.method=='Tail k/N')&(R.n_matched<R.usable)].copy()
    names=v.run.unique()
    lab=[s.replace('DataDecide-','').replace('-150M / small-aux-','   ·   aux ').replace('dclm-baseline','DCLM').replace('fineweb-edu','FW Edu').replace('fineweb-pro','FW Pro').replace('c4','C4') for s in names]
    data=np.array([[v[(v.run==r)&(v.estimator==e)][m].iloc[0] for e in E for m in ['rho_matched','rho']] for r in names])
    heat(f,[.222,.302,.47,.113],data,lab,['Slope-MP\n≤38,157','Slope-MP\nall','MLE\n≤38,157','MLE\nall'],fs=10,gap=(2,))
    f.text(.727,.383,'All three longest runs flip',weight='bold',fontsize=10.7)
    f.text(.727,.355,'from negative to positive',fontsize=10.7)
    f.text(.727,.327,'MLE ρ over the full run.',fontsize=10.7)
    label(f,.05,.25,'C   Ettin’s sequence-start token, tail-weighted K + Q')
    names=[f'ettin-decoder-{i}m' for i in [17,32,68,150,400] if f'ettin-decoder-{i}m' in set(Y.model)]
    table=[[Y[(Y.model==r)&(Y.estimator==e)&(Y.scope=='KQ')][m].iloc[0] for e in E for m in ['rho_plain','rho_used']] for r in names]
    heat(f,[.222,.075,.47,.11],table,[n.split('-')[-1].upper() for n in names],['Slope-MP\nplain','Slope-MP\nwith BOS','MLE\nplain','MLE\nwith BOS'],fs=10,gap=(2,))
    f.text(.727,.16,'Slope-MP flips in every row.',weight='bold',fontsize=10.7)
    f.text(.727,.131,'The main analysis uses BOS',fontsize=10.7)
    f.text(.727,.102,'with identical target tokens.',fontsize=10.7)
    note(f,.032,'Panel A uses the same eligible blocks in each comparison. B and C show sensitivity, without identifying a cause.',size=10)
    write(f)
def per_run():
    fig=page('Run detail','Training runs by model and size','Tail-weighted K + Q. Positive ρ indicates a smaller value at lower perplexity. Columns report both distance tests.',12.5)
    x=T[T.cohort!='DataDecide'].copy()
    ids=[]
    for group in coh:
        if group=='DataDecide':continue
        sub=x[x.cohort==group].run.unique()
        import re
        def order_key(s):
            nums=re.findall(r'(\d+)([mb])',s.lower())
            return int(nums[0][0])*(1000 if nums[0][1]=='b' else 1) if nums else 0
        ids+=sorted(sub,key=order_key)
    def display(s):
        return s.replace('Gemstone-','Gem ').replace('_lr_ablation','   LR').replace('ettin-decoder-','Ettin ').replace('pythia-','Pythia ').replace('hubble-1b-','Hubble 1B ').replace('_toks-standard-hf','').replace('Pico-','Pico ').replace('SmolLM2-','SmolLM2 ').replace('OpenELM-','OpenELM ')
    m=[]
    labs=[]
    cuts=[]
    for r in ids:
        a=x[x.run==r].set_index('estimator')
        if m and a.loc['mle','cohort']!=prev:cuts.append(len(m))
        prev=a.loc['mle','cohort']
        labs.append(display(r)+'   ·   '+str(int(a.loc['mle','n'])))
        m.append([a.loc[e,j] for e in E for j in ['mean_alpha_rho','abs_mean_rho','mean_abs_rho']])
    label(fig,.398,.859,'Slope-MP');label(fig,.731,.859,'MLE')
    heat(fig,[.293,.135,.65,.666],m,labs,['Mean\nα','Distance\nof mean','Mean of\ndistances']*2,fs=9.9,gap=(3,),rowsep=cuts)
    note(fig,.092,'Counts show usable MLE checkpoints. Slope-MP can have fewer valid fits. Exact counts and Kendall τ are in the CSVs.')
    note(fig,.06,'LR denotes the shorter reduced-learning-rate Gemstones controls. Compare each trajectory on its own time range.')
    note(fig,.028,'DataDecide’s 60 runs are listed individually in KQ_tail.csv and the explorer. The remaining rows are shown above.')
    write(fig)
def notes():
    f=page('Methods and scope','What each measurement tests','These are descriptive, within-run comparisons of already trained weights. The sweep did not train any models.',10.35)
    y=.822
    def para(h,lines):
        nonlocal y
        label(f,.046,y,h);y-=.04
        for s in lines:
            for row in textwrap.wrap(s,width=116):
                note(f,y,row,size=10.3);y-=.025
        y-=.027
    pc=read('paired_layers.csv')
    coverage=read('coverage.csv')
    long=read('long_checkpoint.csv')
    bos=', '.join(sorted(long[long.bos==1].family.unique()))
    para('Checkpoint scope',[
        f'{runs} runs include {saves:,} distinct trained model-steps and {len(D):,} K/Q fit attempts. Step zero is excluded, and invalid fits stay missing. The two estimators have {int(pc.n.sum()/2):,} valid matrix-checkpoint pairs in common.',
        f'Pico uses Paloma. Pythia and DataDecide use WikiText-2 test. The other {len(long)} sampled checkpoints use 16 fixed WikiText-2 validation windows per run. Families scored with a sequence-start token include {bos}. Perplexities are comparable only within a run.'])
    para('Interpretation',[
        'For individual matrices, compute Spearman ρ between perplexity and absolute distance to 2 on the same valid checkpoints for both estimators. Require five or more points. Take the median over blocks and then the median over runs. Near-band fractions use each estimator’s available fits.',
        'For averages, normalize weights separately at each checkpoint over valid matrices. Pool K and Q before normalizing. A near-2 pooled result can reflect cancellation, a small set of heavily weighted matrices or both.'])
    para('Weights and estimators',[
        'k counts fitted tail eigenvalues. M and N are the smaller and larger matrix dimensions. D is the KS distance. Confidence uses 1/(D + 0.02), a fit-quality proxy. Effective rank is exp(H) with H the entropy of normalized squared singular values.',
        'ERWAM transfers 36 Shakespeare weights by ordered effective-rank quantile without refitting them. Geometric, shifted and harmonic means are exploratory alternatives. Several rules coincide on square matrices.'])
    para('Limits on inference',[
        'Checkpoints are serially dependent. The archive includes Kendall τ-b, complete-fit and late-stage checks, resampling of evaluation windows and moving-block resampling for longer trajectories. These examine stability within a run. They do not establish how a fresh training run would behave.',
        'The sampled steps vary across families. OpenELM is supplementary. No conclusion about all released checkpoints or about α = 2 as a universal fixed point follows from this comparison.'])
    assert y>0,y
    write(f)

def fixed_check():
    f=page('Holding weights fixed','Can changing weights create a trend?','Mean |α − 2| versus perplexity, using only checkpoints with every K and Q fit valid for that estimator.',10.5)
    cols=['Tail\nlive','Tail\nfixed','Conf. tail\nlive','Conf. tail\nfixed','Eff. rank\nlive','Eff. rank\nfixed','Precision\nlive','Precision\nfixed']
    controls=['Tail k/N','Confidence + tail','Effective rank','Precision proxy']
    for j,e in enumerate(E):
        sub=W[(W.estimator==e)&(W.n_full>=5)]
        label(f,.05,.834-j*.331,en[e])
        raw=sub.groupby(['cohort','method'])[['mean_abs_rho_full','mean_abs_rho_fixed']].median().unstack('method')
        array=raw.reindex(index=coh,columns=[(field,m) for m in controls for field in ['mean_abs_rho_full','mean_abs_rho_fixed']]).values
        heat(f,[.211,.545-j*.331,.745,.24],array,[g+'  ·  '+str(sub[sub.cohort==g].run.nunique()) for g in coh],cols,fs=10.2,gap=(2,4,6),rowsep=(len(coh)-1,))
    note(f,.159,'Live weights change each checkpoint. Fixed weights use each matrix’s mean normalized weight over the run.',True,10.1)
    note(f,.117,'Each pair uses the same complete checkpoints. A minimum of five is required. Counts show eligible runs.')
    note(f,.082,'Tail uses k/N. Confidence × tail uses (k/M)/(D + 0.02). Effective rank uses exp(H). Precision uses k/(α − 1)².')
    note(f,.047,'The precision proxy rewards low α by construction. A positive result that disappears with fixed weights is fragile.')
    write(f)
def roles():
    f=page('Role averages','Do keys and queries tell the same story?','Each cell is the median run correlation of perplexity with the distance of the role average from 2.',10.4)
    cols=['Tail\nK','Tail\nQ','Confidence\nK','Confidence\nQ','Eff. rank\nK','Eff. rank\nQ','RG geom.\nK','RG geom.\nQ']
    controls=['Tail k/N','Regularized KS','Effective rank','RG geometric']
    for j,e in enumerate(E):
        label(f,.05,.834-j*.331,en[e])
        raw=[[agg(g,e,r,'rho_distance',m) for m in controls for r in ['K','Q']] for g in coh]
        heat(f,[.211,.545-j*.331,.745,.24],raw,[hrows(g) for g in coh],cols,fs=10.2,gap=(2,4,6),rowsep=(len(coh)-1,))
    note(f,.155,'Positive ρ means the role average is closer to 2 at lower perplexity. A negative value means farther away.',True,10.1)
    note(f,.11,'Tail uses k/N. Confidence uses 1/(D + 0.02) alone. Effective rank uses exp(H). RG geometric uses exp(mean log α).')
    note(f,.068,'Each method uses valid fits for that role. Counts refer to runs. The full sweep includes separate K, Q and K + Q.')
    write(f)

def billion():
    f=page('One billion parameters','Hubble, Ettin and the two OLMo runs','Tail-weighted α versus perplexity, shown for K, Q and the pooled matrices. Lower perplexity is to the left.',12.7)
    legend(f,.185,.875,['Keys','Queries','Pooled K + Q'],[blue,orange,teal],.245)
    ids=['hubble-1b-100b_toks-standard-hf','hubble-1b-500b_toks-standard-hf','ettin-decoder-1b','OLMo-1B','OLMo-2-0425-1B']
    lbl=['Hubble    /    100B tokens','Hubble    /    500B tokens','Ettin 1B','OLMo 1B','OLMo 2   ·   from step 260k']
    data=P[(P.method=='Tail k/N')&P.run.isin(ids)]
    for i,run in enumerate(ids):
        q=data[data.run==run]
        if i==4:q=q[q.step>300]
        for j,e in enumerate(E):
            ax=f.add_axes([.092+.472*j,.715-.142*i,.393,.097]);clean(ax)
            ax.set_title(lbl[i]+'    /    '+en[e],loc='left',fontsize=10.5,weight='bold',pad=6)
            ax.axhline(2,color=night,ls='--',lw=.85)
            for r,col in zip(['K','Q','KQ'],[blue,orange,teal]):
                a=q[(q.estimator==e)&(q.role==r)].dropna(subset=['alpha'])
                for full,h in a.groupby(a.n>=a.total*.5):
                    ax.scatter(h.ppl,h.alpha,s=29,c=col if full else 'white',edgecolors=col,lw=1,marker='o' if r!='KQ' else 'D',alpha=.91,zorder=4)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=.065,y=.1)
            if j==0:ax.set_ylabel('Mean α')
            if i==4:ax.set_xlabel('Perplexity',labelpad=4)
    note(f,.077,'Open symbols mark fewer than half the fits available. OLMo 2 step 300 has one usable Slope-MP fit out of 32.',True,10)
    note(f,.047,'For OLMo 2, ρ of mean Slope-MP α with perplexity is +0.333 overall and +1.000 across the seven later checkpoints.')
    note(f,.021,'The full tables retain the first checkpoint. The 50% coverage threshold is a sensitivity check.',size=10)
    write(f,'KQ_1B')

checks()
per_run()
roles()
fixed_check()
billion()
notes()
pdf.close()

