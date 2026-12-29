"""Build audit tables and figures from search outputs. No fitting."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path("results")
rules=['KS','AD','tailKS','balancedKS','jointAD']
labels=['Full KS','Full AD','Tail KS','Balanced KS','Joint AD']
colors=['#174782','#bc4a23','#06786b','#7144a2','#a87100']
w=pd.read_csv(out/'winners.csv')
p=pd.read_csv(out/'profiles.csv')
c=pd.read_csv(out/'controls.csv')
c['design']=c.matrix.str.split(':').str[0]
c['ae']=(c.alpha-c.truth_alpha).abs()
c['ke']=(c.k-c.truth_k).abs()
c['oe']=(c.pop_onset/c.truth_ratio-1).abs()*100
c.loc[c.truth_alpha.isna(),['ke','oe']]=np.nan
c['hit']=(c.ae<=.25).where(c.truth_alpha.notna()).astype(float)
c['joint_hit']=((c.ae<=.25)&(c.ke<=4)&(c.oe<=25)).where(c.truth_alpha.notna()).astype(float)
c['alpha_boundary']=c.edge_alpha
c['small']=c.k<=2
summary=[]
for key,df in [('all_PL',c[c.truth_alpha.notna()]),('all_null',c[c.truth_alpha.isna()]),*c.groupby('design')]:
    for rule in rules:
        s=df[df.rule==rule]
        summary.append(dict(design=key,rule=rule,n=len(s),alpha_MAE=s.ae.mean(),
            alpha_median_AE=s.ae.median() if s.ae.count() else np.nan,k_MAE=s.ke.mean(),onset_median_abs_pct=s.oe.median() if s.oe.count() else np.nan,
            within_025=s.hit.sum() if s.hit.count() else np.nan,joint_hit=s.joint_hit.sum() if s.joint_hit.count() else np.nan,
            raw_PL_wins=s.pareto_wins.sum(),on_alpha_edge=s.alpha_boundary.sum(),k_le_2=s.small.sum(),
            test_full_KS=s.test_KS.mean(),test_tail_KS=s.test_tailKS.mean(),undefined_test_tail=(~np.isfinite(s.test_tailKS)).sum()))
sm=pd.DataFrame(summary)
sm.to_csv(out/'recovery.csv',index=False)
m=w[w.family=='Pareto']
assert len(m)==40 and len(w)==120 and len(c)==400 and len(p)==840
assert not m[rules].isna().any().any()
sub=m[m.matrix=='K1'].set_index('rule').loc[rules]
for rule in rules:
    assert sub.loc[rule,rule] <= sub[rule].min()+1e-10
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'axes.edgecolor':'#a5b3bc','axes.titleweight':'bold',
                    'text.color':'#172c42','xtick.color':'#365168','ytick.color':'#365168'})
fig,ax=plt.subplots(2,1,figsize=(10,7.7),sharex=True)
fig.subplots_adjust(top=.80,bottom=.14,left=.10,right=.97,hspace=.26)
fig.text(.045,.943,'Muon L1 K  |  Which exponents fit the spectrum?',fontsize=18,weight='bold')
fig.text(.045,.902,'Shakespeare   /   seed 1340   /   step 547,250   /   128 eigenvalues',fontsize=11)
for i,rule in enumerate(rules):
    e=p[(p.matrix=='K1')&(p.rule==rule)].sort_values('alpha')
    for j,y in enumerate([e.percent_over_best,e.k]):
        ax[j].plot(e.alpha,y,label=labels[i],color=colors[i],linewidth=1.7,marker='o',ms=3.2,alpha=.88)
        if j==0:
            ax[j].scatter([sub.loc[rule,'alpha']],[0],s=64,ec=colors[i],fc='white',lw=2,zorder=3)
ax[0].set_yscale('symlog',linthresh=5)
ax[0].axhspan(0,5,color='#e4edf2',alpha=.6,zorder=-2)
ax[0].set_yticks([0,5,10,25,50,100,200,500],['0','5','10','25','50','100','200','500'])
ax[0].set_ylim(-.8,max(11,p[p.matrix=='K1'].percent_over_best.max()*1.2))
ax[0].set_ylabel('Loss above minimum (%)')
ax[1].set_yscale('log',base=2)
ax[1].set_yticks([1,2,4,8,16,32,64,128],['1','2','4','8','16','32','64','128'])
ax[1].set_ylabel('Population count  k')
ax[1].set_xlabel('Population exponent  α')
ax[1].set_xticks([1.1,1.5,2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.,6.5])
for a in ax:
    a.grid(axis='y',alpha=.23)
    a.set_axisbelow(True)
    a.set_xlim(1.,6.6)
ax[0].legend(ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.49,1.02),columnspacing=1.4)
fig.text(.045,.042,'Each point minimizes one loss over population count, onset ratio and scale. Shading marks 5% above each minimum.\nThe lower panel shows the selected population count at each α. It is not a measured sample rank.',fontsize=10)
fig.savefig(out/'K1_profiles.png',dpi=165)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(10.4,5.3))
fig.subplots_adjust(top=.78,bottom=.20,left=.16,right=.94,wspace=.33)
fig.text(.05,.915,'Do the scoring rules recover the generating parameters?',fontsize=16.2,weight='bold')
fig.text(.05,.855,'Finite 128 × 128 Wishart matrices   /   16 paired trials per design',fontsize=11)
for j,(title,field,design,den) in enumerate([('α within 0.25 of truth','within_025','all_PL',48),
                             ('Pareto wins on non-Pareto data','raw_PL_wins','all_null',32)]):
    v=sm[sm.design==design][field].values
    a=ax[j]
    a.barh(range(5),v/den*100,color=colors,height=.58)
    a.invert_yaxis()
    a.set_yticks(range(5),labels if j==0 else ['']*5)
    a.set_xlim(0,113)
    a.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    a.set_title(title,loc='left',pad=14,fontsize=11.5)
    a.grid(axis='x',alpha=.2)
    a.set_axisbelow(True)
    for i,b in enumerate(v):
        a.text(100*b/den+2,i,f'{int(b)}/{den}',va='center',fontsize=9.5)
fig.text(.05,.055,'Left  |  Higher is better across three Pareto designs.     Right  |  Lower is better across MP and two-atom controls.\nRaw wins use unpenalized training loss. These counts do not give calibrated significance levels.',fontsize=9.7)
fig.savefig(out/'controls.png',dpi=165)
# Observed rank and full CDF residuals, with one common set of rules.
import json
from bank import MODELS
x=np.array(json.loads(Path('spectra.json').read_text())['K1'])
u=(np.arange(len(x))+.5)/len(x)
fig,ax=plt.subplots(1,2,figsize=(11,5.85))
fig.subplots_adjust(left=.09,right=.965,top=.75,bottom=.21,wspace=.27)
fig.text(.04,.92,'Muon L1 K  |  Same eigenvalues, different objectives',fontsize=17,weight='bold')
fig.text(.04,.86,'Each curve uses the Pareto candidate that minimizes the named score.',fontsize=11)
ax[0].scatter(x,1-u,s=12,color='#1c2733',alpha=.8,label='Observed',zorder=5)
for i,rule in enumerate(rules):
    row=sub.loc[rule]
    ii=MODELS.index((row.alpha,row.k,row.ratio))
    z,F=np.load(f'bank/{ii}.npy')
    xf=np.geomspace(x[0],x[-1]*1.2,1500)
    yf=1-np.interp(xf/row.scale,z,F,left=0.,right=1.)
    ax[0].plot(xf,yf,color=colors[i],lw=1.8,label=labels[i],ls=['-','--','-.',':','-'][i])
    ax[1].plot(x,np.interp(x/row.scale,z,F,left=0.,right=1.)-u,lw=1.5,color=colors[i],ls=['-','--','-.',':','-'][i])
ax[0].set(xscale='log',yscale='log',xlim=(1,38),ylim=(.002,1),ylabel='Survival probability',xlabel='Eigenvalue')
ax[1].set(xlabel='Eigenvalue',ylabel='Model CDF − empirical midrank')
ax[1].axhline(0,color='k',lw=.8,alpha=.5)
for a in ax:
    a.grid(alpha=.22)
    a.set_axisbelow(True)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=6,bbox_to_anchor=(.51,.83),frameon=False,columnspacing=1.3)
fig.text(.045,.052,'Left  |  Log–log view above 1. Points use descending midranks divided by 128.     Right  |  All 128 eigenvalues.\nFull KS equals the largest absolute midrank residual plus 1/256. All fits use the same patched 0.9.3 forward solver.',fontsize=9.7)
fig.savefig(out/'K1_fits.png',dpi=165)
