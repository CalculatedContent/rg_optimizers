"""Render the frozen 0.9.3 numerical audit from its saved records."""
import numpy as np, pandas as pd, matplotlib as mpl, json, textwrap
from pathlib import Path
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter,FixedLocator,NullFormatter,NullLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
out=Path('out')
plots=Path('plots')
plots.mkdir(exist_ok=True)
ink='#142D44';muted='#486075';light='#DBE5EA';a='#007C77';b='#CF501A';violet='#7046A8';blue='#245CA6'
mpl.rcParams.update({'font.size':9,'text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':light,
    'xtick.color':muted,'ytick.color':muted,'axes.spines.right':False,'axes.spines.top':False,
    'axes.axisbelow':True,'axes.grid':True,'grid.color':light,'grid.linewidth':.55,
    'xtick.major.size':0,'ytick.major.size':0,'axes.labelpad':5,'xtick.major.pad':4,
    'ytick.major.pad':4,'pdf.fonttype':42,'axes.titlecolor':ink,'font.family':'DejaVu Sans'})
def read(name):return pd.read_csv(out/(name+'.csv'),float_precision='round_trip')
sol=read('solutions')
trace=read('paths')
raw={k:json.load(open(out/(k+'.json'))) for k in ('AA','BB','AB','BA')}
sweep=read('sweep_sweep')
trials=pd.concat([read('sweep_A'),read('sweep_B')])
ref=read('comparison')
profile=read('profile')
null=read('controls')
win=read('windows')
x=read('spectrum').eigenvalue.values
fit=np.load(out/'curves.npz')
grid=fit['lambda']
u=(np.arange(128)+.5)/128
names=['Center','α − 0.5','α + 0.5','Fraction ÷ 2','Fraction × 2','Scale ÷ 1.25','Scale × 1.25','Ratio × 1.25']
sources=[('AA','A',a),('BB','B',b)]
models=[('AA3','A    α = 1.962',a,'-'),('BB3','B    α = 6.500',b,'-'),('mp','Square MP',muted,':'),('two','Two masses',violet,'--')]
def page(i,title,subtitle):
    global fig,pg
    pg=i;fig=plt.figure(figsize=(10,11.5))
    fig.add_artist(Rectangle((0,.99),1,.01,transform=fig.transFigure,facecolor=a))
    text(.065,.955,'WEIGHTWATCHER   /   0.9.3       +       TINY SHAKESPEARE',9,a,True)
    text(.935,.955,'MUON CONTROL     /     L1 K',9,muted,True,'right')
    text(.063,.906,title,21,ink,False,family='DejaVu Serif')
    text(.065,.875,subtitle,10,muted)
    rule(.85);rule(.055)
    text(.065,.028,'SEED 1340     /     STEP 547,250     /     BLOCK 1 KEY     /     128 × 128',8,muted,True)
    text(.935,.028,f'{i:02d}',10,ink,True,'right')
def text(x0,y,s,size=10,color=ink,bold=False,align='left',**kw):
    return fig.text(x0,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align,**kw)
def rule(y):
    fig.add_artist(Line2D([.065,.935],[y,y],transform=fig.transFigure,color=light,lw=.8))
def para(y,s,width=111,size=10):
    return text(.065,y,textwrap.fill(s,width),size,ink,va='top',linespacing=1.46)
def section(y,s):text(.065,y,s,12,a,True)
def ax(rect,title='',fs=10.5):
    z=fig.add_axes(rect)
    if title:z.set_title(title,loc='left',size=fs,weight='bold',pad=10)
    return z
def table(y,labels,items,widths,row=.029,sz=9,highlight=()):
    assert np.isclose(sum(widths),.87)
    for j,values in enumerate([labels]+items):
        top=y-row*j
        color=ink if j==0 else ('#DFF1EB' if j in highlight else ('#EFF4F7' if j%2 else '#FFFFFF'))
        fig.add_artist(Rectangle((.065,top-row),.87,row,transform=fig.transFigure,facecolor=color,zorder=-1))
        left=.065
        for i,(v,w) in enumerate(zip(values,widths)):
            text(left+w-.009 if i else left+.009,top-row*.66,str(v),sz,'white' if j==0 else ink,j==0 or i==0 or j in highlight,'right' if i else 'left')
            left+=w
    return y-row*(len(items)+1)
def save(name):
    pdf.savefig(fig)
    fig.savefig(plots/(name+'.png'),dpi=160,facecolor='white')
    plt.close(fig)
def legends(y,items):
    fig.legend([Line2D([],[],color=c,lw=2,ls=ls) for s,c,ls in items],[s for s,c,ls in items],
            loc='center',bbox_to_anchor=(.5,y),ncol=len(items),frameon=False,fontsize=9)
def ticks(z,vals):
    z.set_xticks(vals,[str(t) for t in vals])
    z.xaxis.set_minor_locator(NullLocator())
def clean(z,lim=(.1,42)):
    z.set_xscale('log');z.set_yscale('log');z.set_xlim(*lim);z.set_ylim(.002,1.2)
    z.set_yticks([.01,.1,1],['0.01','0.1','1'])
    z.yaxis.set_minor_locator(NullLocator())
    z.scatter(x,1-u,s=9,color=ink,linewidths=0,zorder=4)
def plotcurve(z,key,col,ls='-',lw=1.9):
    z.plot(grid,np.maximum(1-fit[key],1.e-6),c=col,lw=lw,ls=ls)
def overview():
    page(1,'Why Silverstein jumped from 1.962 to 6.500','Both runs chose start 3, the Slope-MP exponent plus 0.5. A small change in the seed changed the solver’s path.')
    legends(.824,[('A    original fit',a,'-'),('B    replay',b,'--')])
    z=ax([.21,.542,.701,.232],'Eight starts per run   /   fitted population exponent')
    for k in range(8):
        z.axhline(k,c=light,lw=.55)
    z.yaxis.grid(False)
    for j,(q,label,c) in enumerate(sources):
        d=sol[sol.run==q]
        y=np.arange(8)+(j-.5)*.27
        z.scatter(d.alpha,y,c=c,s=36,marker=['o','D'][j],zorder=5)
        z.annotate(f'{d.alpha.iloc[2]:.4f}',(d.alpha.iloc[2],y[2]),xytext=(9,0) if not j else (-9,0),textcoords='offset points',va='center',ha='left' if not j else 'right',color=c,weight='bold')
    z.set_yticks(np.arange(8),[f'{i+1}   {v}' for i,v in enumerate(names)]);z.set_ylim(7.55,-.56)
    z.set_xticks([1.08,2,3,4,5,6,6.5]);z.set_xlim(1,6.65);z.set_xlabel('Silverstein α')
    z.axvspan(1,6.65,ymin=(7.55-2.48)/8.11,ymax=(7.55-1.52)/8.11,facecolor='#E7F3F1',zorder=-2)
    z=ax([.116,.245,.337,.19],'Start 3   /   accepted steps')
    for q,label,c in sources:
        d=trace[(trace.run==q)&(trace.no==3)]
        z.plot([1,*d.nfev],[sol[(sol.run==q)&(sol.no==3)].alpha_init.iloc[0],*d.alpha],lw=1.8,color=c,ls='--' if label=='B' else '-',marker='o',ms=3)
    z.set(xlabel='Function evaluations',ylabel='α',ylim=(1,7),xticks=[1,7,15,25,37])
    z.annotate('A stops at 7',(7,1.962),xytext=(11,2.8),color=a,weight='bold',arrowprops={'arrowstyle':'-','color':a})
    z.annotate('B hits the bound',(35,6.48),xytext=(17,5.35),color=b,weight='bold')
    z=ax([.58,.245,.338,.19],'Same data   /   fitted survival')
    clean(z,(1,43));ticks(z,[1,2,5,10,20,40])
    plotcurve(z,'AA3',a);plotcurve(z,'BB3',b,'--')
    z.set(xlabel='Eigenvalue λ = σ²',ylabel='P(Λ ≥ λ)')
    section(.163,'The two estimates imply different populations')
    para(.145,'The Slope-MP exponent changed by 0.000044. Both searches chose start 3, which adds 0.5 to that exponent. Run A stopped at 1.962 with 6 inferred tail modes. Run B put 122 modes in the tail and reached the upper bound. Neither result establishes a stable power-law exponent for this matrix.')
    save('01-summary')
def starts():
    page(2,'All sixteen solutions','Starts 2 through 8 change one coordinate of the clipped Slope-MP seed. The green rows won their respective runs.')
    for n,(q,label,c) in enumerate(sources):
        y=.811-.34*n
        r=raw[q]['mp']
        text(.065,y,f'Run {label}    /    Slope-MP α = {r["alpha"]:.9f}     •     fraction = {r["tail_weight"]:.9f}     •     scale = {r["bulk_mean"]:.8f}',10,c,True)
        items=[]
        for t in sol[sol.run==q].itertuples():
            items.append([str(t.no)+'  '+names[t.no-1],f'{t.alpha:.5f}',f'{t.population_fraction:.4f}',f'{t.population_scale:.3f}',f'{t.population_onset:.3f}',t.k,f'{t.cost:.5f}',f'{t.cdf_ks:.5f}',f'{t.tail_ks:.5f}',t.nfev])
        table(y-.021,['Start','α','Fraction','Scale','Onset','k','Cost','Full KS','Tail KS','Calls'],items,[.174,.078,.089,.071,.076,.046,.094,.089,.091,.062],row=.029,sz=8.3,highlight=[3])
    para(.174,'The initial onset-to-scale ratio is about 0.000014 in each run. WeightWatcher clips it to 1. Decreasing it again duplicates the center, leaving eight distinct starts. The α decrease clips to 1.08. All 16 fits passed the numerical checks. Cost and full KS use the fitting grid. Tail KS uses a finer grid and 13 strict exceedances. Lower scores indicate closer agreement.',width=117,size=9.4)
    save('02-all-solutions')
def small():
    page(3,'How the eight starting points fit the tail','Each panel uses the same axes. Points are the 128 eigenvalues at empirical survival midranks, zoomed to λ ≥ 5.')
    legends(.82,[('A    model survival',a,'-'),('B    model survival',b,'--')])
    for i,name in enumerate(names):
        left=.114+.443*(i%2);bot=.644-.168*(i//2)
        z=ax([left,bot,.355,.111],f'{i+1}   {name}'+('    •    selected' if i==2 else ''),9.7)
        clean(z,(5,42));ticks(z,[5,10,15,20,30,40])
        for j,(q,label,c) in enumerate(sources):
            k=q+str(i+1)
            plotcurve(z,k,c,['-','--'][j],1.7)
            z.text(.025,.32-.19*j,f'{label}   α {sol[(sol.run==q)&(sol.no==i+1)].alpha.iloc[0]:.4f}',transform=z.transAxes,color=c,fontsize=8.3,weight='bold')
        if i%2==0:z.set_ylabel('Survival')
        if i>=6:z.set_xlabel('Eigenvalue λ')
        if i==2:z.set_facecolor('#EFF9F7')
    para(.075,'Curves use the stratified CDF used for selection. Similar sample spectra can arise from very different populations.',width=135,size=8.6)
    save('03-survival-all')
def divergence():
    page(4,'The third trial separates the two paths','Each solver begins near α = 1.6528. Its first accepted step changes α to about 1.60.')
    legends(.824,[('Run A',a,'-'),('Run B',b,'--')])
    for j,(var,label) in enumerate([('cost','Robust CDF cost'),('fraction','Population tail fraction')]):
        z=ax([.122+.455*j,.557,.346,.203],label)
        for q,l,c in sources:
            u1=trace[(trace.run==q)&(trace.no==3)]
            init=raw[q]['starts'][2]['calls'][0]
            z.plot([1,*u1.nfev],[init[-1 if j==0 else 1],*u1[var]],color=c,ls='-' if l=='A' else '--',marker='o',ms=3,lw=1.8)
        z.set_xlabel('Function evaluations');z.set_xticks([1,7,15,25,37])
    section(.475,'Same early cost, different trial steps')
    items=[]
    for q,l,c in sources:
        row=raw[q]['starts'][2]
        for ix,stage in [(0,'Initial'),(5,'Accepted'),(10,'Rejected' if q=='AA' else 'Accepted')]:
            alpha,f,lg,lr,cost=row['calls'][ix]
            items.append([l+'    /    '+str(1+ix//5),stage,f'{alpha:.6f}',f'{f:.6f}',f'{np.exp(lr):.6f}',f'{cost:.7f}'])
    table(.455,['Run / call','Decision','α','Fraction','Onset / scale','Cost'],items,[.12,.14,.14,.14,.17,.16],highlight=[3,6],row=.0275)
    section(.228,'Why A stopped near 2')
    para(.208,'Run A rejects a step to 2.009 because its cost rises. Its next step reaches only 1.715. By call 7 its relative cost reduction is 0.000474, just under the 0.0005 stopping threshold. Run B accepts a much larger step to 2.666 and continues for 37 evaluations. Tightening only ftol to 10⁻⁸ sends the original A start to 6.500 after 55 evaluations. The early stop gives little evidence for a separate optimum.',width=116,size=9.6)
    save('04-optimizer-path')
def perturb():
    page(5,'A tiny change in the seed can flip the result','I crossed the two Slope-MP seeds with both numerical settings. The winning exponent followed the seed.')
    items=[]
    for q in ['AA','AB','BA','BB']:
        d=sol[sol.run==q].iloc[2]
        items.append([q[0],q[1],f'{d.alpha_init:.9f}',f'{d.alpha:.6f}',int(d.k),f'{d.cost:.6f}',f'{d.tail_ks:.6f}'])
    table(.819,['CPU setting','Seed','Start 3 α','Selected α','k','Cost','Tail KS'],items,[.15,.08,.16,.14,.07,.134,.136],row=.028)
    z=ax([.119,.398,.787,.197],'Interpolate the two seeds   /   41 runs of start 3 on setting B')
    d=sweep.iloc[:41];t=np.linspace(0,1,41)
    z.vlines(t,1.5,d.alpha,color='#BCCAD5',lw=.8);z.scatter(t,d.alpha,c=np.where(d.cap_hit,b,a),s=29,zorder=4)
    z.set(xlim=(-.015,1.015),ylim=(1.4,7.2),yticks=[2,3,4,5,6.5],ylabel='Final α',xlabel='Interpolation weight t     •     0 = seed A, 1 = seed B')
    z.text(.48,.58,'21 of 41 reached the bound',color=b,transform=z.transAxes,weight='bold')
    section(.318,'Replace one starting coordinate at a time')
    mix=sweep.iloc[41:]
    ans=[]
    for r in mix.itertuples():
        ans.append([r.label,f'{r.alpha:.5f}',r.k,f'{r.cost:.5f}'])
    table(.299,['α, f, scale','Final α','k','Cost','α, f, scale','Final α','k','Cost'],[ans[i]+ans[i+4] for i in range(4)],[.115,.121,.075,.124]*2,row=.025,sz=8.6)
    para(.146,'Each letter gives the source of one coordinate. Replacing only the original α (BAA) or only the fraction (ABA) sends the result to 6.5. Replacing both together (BBA) returns 1.943. These outcomes describe a deterministic sensitivity test.',width=116,size=9.5)
    save('05-initialization')
def compare():
    page(6,'The ranking depends on the scoring window','The two runs produced different candidate sets. WeightWatcher never compared these two winners directly.')
    legends(.82,[(lab,c,st) for key,lab,c,st in models])
    z=ax([.119,.527,.348,.221],'Conditional survival   /   top 13')
    h=13;t=x[-h-1]
    z.scatter(x[-h:],1-(np.arange(h)+.5)/h,color=ink,s=17,zorder=5)
    for k,l,c,ls in models:
        y=fit[k]
        z.plot(grid,(1-y)/(1-y[np.searchsorted(grid,t)]),c=c,ls=ls,lw=1.7)
    z.set(xlim=(20.2,32.4),ylim=(-.02,1.05),xlabel='Eigenvalue λ',ylabel='Survival above 20.222')
    z=ax([.578,.527,.343,.221],'Vary the threshold   /   same fits')
    for k,l,c,ls in models:
        d=win[(win.model==k)&(win.h.between(6,28))]
        z.plot(d.h,d.ks,color=c,ls=ls,marker='o',ms=2.3,lw=1.65)
    z.axvspan(12.6,14.4,color='#E3ECF2',zorder=-2)
    z.set(xticks=[6,10,13,16,20,24,28],xlabel='Number of strict exceedances',ylabel='Conditional KS')
    section(.442,'Score every model on the same eigenvalues')
    rows=[]
    for i,(k,lab,c,ls) in enumerate(models):
        r=ref[ref.model==k].iloc[0]
        rows.append([lab]+[f'{r[v]:.5f}' for v in ['cost','ks_full','ks13','ks14']]+[f'{r.predicted_above_max:.2f}'])
    table(.42,['Model','Cost','Full KS','KS 13','KS 14','Above max'],rows,[.205,.125,.13,.13,.13,.15],row=.03)
    para(.248,'With 13 exceedances, A leads B by 0.0031. Include one more eigenvalue and B leads by 0.0088. The original 40-atom grid would also give B a slight edge at 13. Production uses the finer grid for selection. Above max gives the expected number of modes beyond the observed maximum under each fitted distribution.',width=116,size=9.6)
    para(.14,'All metrics in this table use the refined scoring CDF or the corresponding reference model. The fitting cost on page 2 uses the coarser CDF. The MP and two-mass models are diagnostic controls outside the original search. These comparisons use the training spectrum itself.',width=116,size=9.6)
    save('06-tail-ks')
def profilepage():
    page(7,'What if α can exceed 6.5?','I held α fixed and refit the other three parameters from both winning configurations at each of 30 values.')
    d=profile.loc[profile.groupby('alpha').cost.idxmin()].sort_values('alpha')
    for i,(col,title) in enumerate([('cost','Lowest observed CDF cost'),('ks13','Tail KS at the lower-cost fit')]):
        z=ax([.12+.455*i,.536,.345,.226],title)
        z.set_xscale('log');ticks(z,[1.1,2,4,6.5,12,30,100]);z.set_xlim(1.05,110)
        z.axvspan(6.5,110,color='#FCEDE5',zorder=-1)
        z.plot(d.alpha,d[col],c=ink,lw=1.35)
        z.scatter(d.alpha,d[col],c=np.where(d.alpha>6.5,b,a),s=19,zorder=4)
        z.axvline(6.5,c=b,lw=1,ls=':')
        z.set_xlabel('Fixed α   /   log scale')
    section(.45,'The apparent tail takes over the bulk')
    rows=[]
    for r in d[d.alpha.isin([2.,4.,6.5,10.,20.,100.])].itertuples():
        rows.append([f'{r.alpha:g}',f'{r.population_fraction:.4f}',f'{r.population_scale:.4f}',f'{r.population_onset:.4f}',r.k,f'{r.cost:.5f}',f'{r.ks13:.5f}'])
    table(.427,['Fixed α','Fraction','Scale','Onset','k','Cost','Tail KS'],rows,[.116,.135,.131,.137,.066,.142,.143],row=.026,highlight=[3])
    para(.218,'Above 6.5, the fitted cost continues to fall. At α = 100, about 94% of the population lies in a narrow component above the onset. As α grows, its Pareto quantiles collapse toward that onset. A model with two point masses gives a similar fit without any power-law tail.',width=116,size=9.6)
    para(.129,'The shaded region is an exploratory extension outside WeightWatcher’s allowed range. This two-start numerical profile provides upper bounds on minimum cost. It cannot establish a global optimum or a true exponent.',width=116,size=9.6)
    save('07-fixed-alpha')
def bulkpage():
    page(8,'The largest eigenvalue is near the square MP edge','The lower spectrum carries structure. The upper 13 modes span only 0.196 decades above their threshold.')
    z=ax([.121,.558,.342,.206],'Largest eigenvalue vs MP edge')
    z.hist(null.edge_ratio,bins=44,color='#9ACAC7',edgecolor='white',linewidth=.25)
    z.axvline(x[-1]/(4*x.mean()),color=b,lw=2)
    z.text(.96,.9,'Observed 1.0145',ha='right',color=b,weight='bold',transform=z.transAxes)
    z.set(xlabel='λ max / (4 × mean λ)',ylabel='Gaussian controls')
    z=ax([.576,.558,.345,.206],'Hill exponent vs tail count')
    t=win[win.model=='AA3']
    z.plot(t.h,t.hill,color=ink,lw=1.75)
    z.axhline(2.,ls='--',c=muted,lw=1)
    for h in [13,64]:
        val=t.loc[t.h==h,'hill'].iloc[0]
        z.scatter([h],[val],s=30,c=b,zorder=4)
        z.annotate(f'{val:.2f}',(h,val),xytext=(6,4) if h==13 else (-26,11),textcoords='offset points',color=b,weight='bold')
    z.set(xlabel='Largest modes used',ylabel='Sample density exponent α',xticks=[3,13,26,40,52,64])
    section(.478,'Reference distribution   /   10,000 Gaussian matrices')
    rows=[]
    for k,l,obs in [('edge_ratio','Edge ratio',x[-1]/(4*x.mean())),('alpha13','Hill, 13 modes',t.loc[t.h==13,'hill'].iloc[0]),('alpha64','Hill, 64 modes',t.loc[t.h==64,'hill'].iloc[0]),('KS','Full MP KS',.030112163333008063)]:
        r=null[k]
        rows.append([l,f'{obs:.5f}',f'{r.median():.5f}',f'{r.quantile(.025):.5f} – {r.quantile(.975):.5f}',f'{sum(r>=obs):,}'])
    table(.45,['Statistic','Observed','Null median','Central 95%','At least as large'],rows,[.179,.126,.143,.232,.19],row=.03)
    para(.269,'Each reference matrix has 128 × 128 independent standard Gaussian entries. I scale each spectrum by its own mean. The observed maximum of 31.739 exceeds the mean-scaled MP edge of 31.286 by 1.45%. Of the 10,000 controls, 606 have an equal or larger edge ratio. Only one has an equal or larger full-spectrum MP discrepancy.',width=116,size=9.6)
    para(.153,'A Hill estimate near 2 appears when half the spectrum is called the tail, including in the Gaussian controls. The sample spectrum alone does not isolate a sustained α = 2 regime. The reference tests the white Gaussian case only.',width=116,size=9.6)
    save('08-square-null')
def closing():
    page(9,'What I would change in the diagnostic','Flag the fitted exponent as unstable for this layer. Keep both candidate distributions available for inspection.')
    section(.811,'A one-setting change can move the result')
    rows=[]
    for label,cond in [('Default',(trials.ftol==.0005)&(trials['diff']==.003)&(trials.cap==6.5)&(trials.knots==0)),('ftol = 10⁻⁸',trials.ftol<1e-6),('diff_step = 0.001',trials['diff']==.001),('Bulk grid = 1,024',trials.knots>0),('Upper bound = 10',trials.cap==10),('Upper bound = 20',trials.cap==20)]:
        pair=trials[cond&(trials.start==3)].set_index('label')
        rows.append([label]+[f'{pair.loc[j,col]:.5f}' for col in ['alpha','cost','ks13'] for j in 'AB'])
    table(.789,['Start 3 only','α A','α B','Cost A','Cost B','KS₁₃ A','KS₁₃ B'],rows,[.204]+[.111]*6,row=.028,sz=8.7)
    para(.566,'The bounds affect the trajectory itself. Raising the upper bound to 20 does not force a steep solution. At fixed α, the profile on page 7 shows that a much lower cost is feasible. Changing only the grid also shifts the answer. These runs test sensitivity to the defaults.',width=116,size=9.6)
    section(.456,'Proposed checks for WeightWatcher')
    para(.434,'1. Save every start, accepted path, stopping reason, fitted fraction and conditional KS. Include a warning when the preferred α is at a bound, or when a nearby seed gives an incompatible fraction.',width=116,size=9.6)
    para(.359,'2. Refit sensitive candidates more tightly. Retain candidates from both runs and compare them on a common scoring grid. Report full CDF error and conditional KS at adjacent windows separately.',width=116,size=9.6)
    para(.284,'3. Compare against square MP and a two-mass covariance reference. The fitted two-mass model here puts 5.83% at 0.415 and 94.17% at 8.305. Its ratio also reaches the imposed limit of 20. This model provides a competing explanation.',width=116,size=9.6)
    section(.18,'Reproduction')
    para(.159,'WeightWatcher 0.9.3 at 16d3856c, NumPy 2.3.5, SciPy 1.17.0 and one BLAS thread. A uses OpenBLAS Haswell with NumPy AVX-512 disabled. B uses SkylakeX with native NumPy dispatch. These settings reproduce the stored values. These values cannot identify the original hardware.',width=117,size=9.4)
    save('09-diagnostics')
def appendix():
    page(10,'All starts with the seeds exchanged','The optimizer receives the other run’s four clipped starting parameters. Each row reports one final solution.')
    for j,key in enumerate(['AB','BA']):
        y=.803-.337*j
        text(.065,y,'CPU setting '+key[0]+'    /    Slope-MP seed '+key[1],11,a if j==1 else b,True)
        rows=[]
        for t in sol[sol.run==key].itertuples():
            rows.append([str(t.no)+'  '+names[t.no-1],f'{t.alpha:.5f}',f'{t.population_fraction:.4f}',f'{t.population_scale:.3f}',f'{t.population_onset:.3f}',t.k,f'{t.cost:.5f}',f'{t.cdf_ks:.5f}',f'{t.tail_ks:.5f}',t.nfev])
        table(y-.025,['Start','α','Fraction','Scale','Onset','k','Cost','Full KS','Tail KS','Calls'],rows,[.174,.078,.089,.071,.076,.046,.094,.089,.091,.062],row=.029,sz=8.3,highlight=[3])
    para(.162,'The fitted fraction belongs to the population distribution. k is the rounded fraction times 128. It is a proxy for retained rank. To determine how many empirical singular vectors the model actually needs, test truncated weights against validation performance.',width=116,size=9.6)
    save('10-crossed-solutions')
def precision():
    page(11,'One derivative explains part of the jump','The Slope-MP onset falls below the allowed range. Clipping it places the solver very close to a boundary.')
    d=pd.concat([read('precision_A'),read('precision_B')])
    section(.81,'The onset step starts at three billionths')
    para(.788,'WeightWatcher clips onset / scale to 1. The solver moves log(onset / scale) to 10⁻⁶, then uses a relative step of 0.003. That gives a step of 3 × 10⁻⁹. I measured how much this derivative of the residual vector changes against a 3 × 10⁻⁶ step at the same point.',width=114,size=9.6)
    labels=['Default','Larger step only','More bisections only','Both changes']
    tests=[(34,0),(34,3e-6),(52,0),(52,3e-6)]
    items=[]
    for name,(bits,h) in zip(labels,tests):
        mem=d[(d.bisections==bits)&(d.step_floor==h)]
        A=mem[(mem.setting=='A')&(mem.t==0)].iloc[0]
        B=mem[(mem.setting=='B')&(mem.t==1)].iloc[0]
        items.append([name,bits,'3 × 10⁻⁶' if h else 'None',f'{A.alpha:.6f}',f'{B.alpha:.6f}',f'{A.cost:.5f}',f'{B.cost:.5f}'])
    table(.704,['Start 3','Bisections','Step floor','α A','α B','Cost A','Cost B'],items,[.219,.097,.106,.123,.123,.101,.101],row=.029,sz=8.7)
    for i,setting in enumerate('AB'):
        z=ax([.118+.455*i,.293,.35,.193],'Setting '+setting+'   /   nearby starts')
        for j in (0,3):
            bits,h=tests[j]
            s=d[(d.setting==setting)&(d.bisections==bits)&(d.step_floor==h)]
            z.plot(s.t,s.alpha,color=muted if not j else violet,ls='--' if not j else '-',lw=1.4,marker='o' if not j else 'D',ms=3.6)
        z.set(xlim=(-.04,1.04),ylim=(1.25,7),xlabel='Interpolation weight t',yticks=[2,3,4,5,6.5])
        if not i:z.set_ylabel('Final α')
    legends(.223,[('Default',muted,'--'),('Both changes',violet,'-')])
    para(.193,'With 34 bisections, the relative derivative discrepancies were 16.65% for A and 8.40% for B. With 52 bisections both fell below 0.004%. Each change alone sent A to the bound. The comparison step is a numerical reference and the discrepancy measures sensitivity.',width=116,size=9.5)
    para(.111,'The two settings agree more closely with both changes. Moving between the same two starting vectors still changes the result sharply. Improving this derivative leaves the larger identification problem open.',width=116,size=9.5)
    save('11-precision')
def populations():
    page(12,'What the exponents actually describe','Silverstein fits a latent covariance distribution. Sampling that distribution changes the observed spectral shape.')
    legends(.815,[(lab,c,st) for key,lab,c,st in models if key!='mp'])
    z=ax([.122,.526,.35,.219],'Population CDF')
    tau=np.geomspace(.25,60,2000)
    for key,label,col,ls in models[:2]:
        r=sol[(sol.run==key[:2])&(sol.no==3)].iloc[0]
        H=(1-r.population_fraction)*(tau>=r.population_scale)+r.population_fraction*(1-np.maximum(1,tau/r.population_onset)**(1-r.alpha))
        z.plot(tau,H,lw=1.9,color=col,ls=ls)
    par=json.load(open(out/'parameters.json'))
    z.plot(tau,(1-par['large_fraction'])*(tau>=par['small'])+par['large_fraction']*(tau>=par['large']),lw=1.75,color=violet,ls='--')
    z.set_xscale('log');ticks(z,[.3,1,3,8,20,50])
    z.set(xlim=(.25,60),ylim=(-.04,1.04),xlabel='Population eigenvalue τ',ylabel='Cumulative mass')
    z=ax([.576,.526,.35,.219],'Observed spectrum after sampling')
    for key,label,col,ls in models:
        if key!='mp':z.plot(grid,128*(fit[key]-np.interp(grid,x,u)),lw=1.6,color=col,ls=ls)
    z.set_xlim(.0002,33);z.set_xscale('log');ticks(z,[.001,.01,.1,1,10,30])
    z.set(xlabel='Sample eigenvalue λ',ylabel='CDF error in modes')
    z.axhline(0,lw=.8,color=ink)
    section(.435,'The upper 13 eigenvalues under a pure Pareto model')
    orig=pd.read_csv('atlas_rows.csv',float_precision='round_trip').set_index('method')
    h=13
    v=x[-h:]/x[-h-1]
    emp=1-(np.arange(h)+.5)/h
    rows=[]
    for name,alpha,meaning in [('MLE',orig.loc['MLE','alpha'],'Sample tail'),('Slope-MP',orig.loc['Slope-MP','alpha'],'Sample mixture'),('Silverstein A',ref_alpha('AA'),'Population'),('Silverstein B',ref_alpha('BB'),'Population'),('Hill at 13',1+1/np.log(v).mean(),'Sample tail')]:
        surv=v**(1-alpha)
        d=max(abs(emp-surv))+.5/h
        rmse=np.mean(np.log10(emp/surv)**2)**.5
        if name in orig.index:assert abs(rmse-orig.loc[name,'common_rmse'])<1e-8
        rows.append([name,meaning,f'{alpha:.5f}',f'{d:.5f}',f'{rmse:.5f}'])
    table(.413,['Method','Original target','α','Pareto KS','Log RMSE (dex)'],rows,[.18,.22,.13,.15,.19],row=.028)
    para(.221,'Each row uses a straight line of slope 1 − α in log survival above 20.222 on the same 13 values. MLE originally used 11 modes at or above 22.318. Slope-MP assigned 2.48% to a component starting at 0.000105, below every observed eigenvalue. Hill at 13 re-estimates the slope here.',width=116,size=9.45)
    para(.136,'Page 6 scores the complete implied distributions. The table above isolates just the slope. The right plot subtracts the interpolated empirical midrank CDF and multiplies by 128. Run A misses especially at the lower edge. Run B uses a steep component to model most of the spectrum.',width=116,size=9.45)
    save('12-population')
def ref_alpha(key):
    return sol.loc[(sol.run==key)&(sol.no==3),'alpha'].iloc[0]
def paths_all():
    page(13,'All 32 optimization paths','Solid lines reproduce the original fits. Broken lines exchange the Slope-MP inputs. Dots mark accepted points.')
    specs=[('AA','CPU A, seed A',a,'-'),('BB','CPU B, seed B',b,'-'),('BA','CPU B, seed A',blue,':'),('AB','CPU A, seed B',violet,'--')]
    legends(.818,[(label,c,ls) for q,label,c,ls in specs])
    for k in range(1,9):
        i=k-1
        z=ax([.113+.455*(i%2),.644-.168*(i//2),.356,.107],f'{k}   {names[i]}'+('   •   selected' if k==3 else ''),9.5)
        for q,label,c,ls in specs:
            d=trace[(trace.run==q)&(trace.no==k)]
            r=sol[(sol.run==q)&(sol.no==k)].iloc[0]
            z.plot([1,*d.nfev],[r.alpha_init,*d.alpha],color=c,ls=ls,marker='o',ms=2.5,lw=1.4)
        if k==3:z.set(ylim=(1.1,7),xticks=[1,10,20,30,40],yticks=[2,4,6.5],facecolor='#EFF9F7')
        else:z.set(ylim=(1.06,1.45),xlim=(.6,20.4),xticks=[1,5,10,15,20],yticks=[1.1,1.2,1.3,1.4])
        if i%2==0:z.set_ylabel('α')
        if k>=7:z.set_xlabel('Function evaluations')
    para(.079,'Start 3 uses wider axes. Several paths coincide. The other seven starts always end below 1.41.',width=125,size=8.8)
    save('13-all-paths')
with PdfPages('Muon-L1-K.pdf',metadata={'Title':'Why Silverstein jumped from 1.962 to 6.500','Author':'Calculated Content research analysis'}) as pdf:
    for f in (overview,starts,small,divergence,perturb,compare,profilepage,bulkpage,closing,appendix,precision,populations,paths_all):f()
