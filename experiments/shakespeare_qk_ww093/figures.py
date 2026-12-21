"""Create the GitHub summary and plots directly from the CSV outputs."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

out=Path(sys.argv[1])
allfits=pd.read_csv(out/'fits.csv')
prod=allfits.query("role=='QTK'")
heads=prod.query("scope=='head' and step==24000").reset_index(drop=True)
alt=prod.query("scope=='head' and step==19500").reset_index(drop=True)
sums=prod.query("scope=='block_sum' and step==24000")
spec=pd.read_csv(out/'Shakespeare_QK_spectra.csv').query("role=='QTK' and step==24000 and scope=='head' and not structural_zero")
null=np.load(out/'head_null_spectra.npz')
rf=pd.read_csv(out/'rotated_fits.csv')
rh=rf.query("scope=='head'")
rn=rh.groupby(['block','head'])[['mle_alpha','slope_alpha']].median().reset_index()
bands=pd.read_csv(out/'null_bands.csv').query("scope=='block_sum' and step==24000")
assert len(spec)==512 and len(heads)==len(alt)==len(rn)==16 and len(rh)==1024
assert np.array_equal(heads[['block','head']].values,rn[['block','head']].values)
ink='#122A42';body='#455D70';teal='#00776E';gold='#BB6A14';red='#C13945';blue='#1563B8';gray='#CBD8E0'
plt.rcParams.update({'font.size':10,'axes.labelcolor':body,'text.color':ink,'axes.edgecolor':gray,
                     'xtick.color':body,'ytick.color':body,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42})
pdf=PdfPages(out/'Shakespeare_QK.pdf',metadata=dict(Title='Shakespeare AdamW | Query-key spectra',Author='Calculated Content'))
def page(n,tag,title,subtitle):
    f=plt.figure(figsize=(11,8.5))
    f.text(.064,.938,'TINY SHAKESPEARE     /     ADAMW     +     WEIGHTWATCHER 0.9.3',color=teal,weight='bold',size=10)
    f.text(.94,.938,tag.upper(),color=body,weight='bold',size=10,ha='right')
    f.text(.064,.872,title,size=22,weight='bold')
    f.text(.064,.826,subtitle,size=11.5,color=body)
    f.add_artist(Line2D([.064,.94],[.078,.078],color=gray,lw=1,transform=f.transFigure))
    f.text(.064,.039,'Seed 1340     /     Step 24,000     /     Validation perplexity 4.302998     /     Best of five native AdamW seeds',color=body,size=9)
    f.text(.94,.039,f'{n}   /   4',size=9,weight='bold',ha='right')
    return f
def finish(f,png=None):
    pdf.savefig(f)
    if png:f.savefig(out/png,dpi=190)
    plt.close(f)
def caption(f,a,b):
    f.text(.064,.138,a,fontsize=10.6,weight='bold')
    f.text(.064,.102,b,fontsize=10,color=body)
def key(f,items):
    f.legend([Line2D([],[],color=c,lw=2.8,marker=m,ms=5) for c,m,t in items],[t for c,m,t in items],
        loc='center left',bbox_to_anchor=(.057,.777),frameon=False,ncol=len(items),fontsize=10.3,columnspacing=2.4)
def panels(f):
    return f.subplots(2,2,gridspec_kw=dict(left=.109,right=.937,top=.703,bottom=.232,wspace=.25,hspace=.58)).flat

assert len(heads)==16 and heads.p_energy_high.eq(.001).all() and alt.p_energy_high.eq(.001).all()
nshift=(heads.slope_alpha<rn.slope_alpha).sum()
ns=(heads.slope_alpha<2).sum()
nm=(heads.mle_alpha<2).sum()
f=page(1,'01   /   Empirical density','The leading mode’s share falls with depth',
       r'Each head scores token pairs through $M_h=W_{Q,h}^{\mathsf{T}}W_{K,h}$. The median leading share falls from 66% to 23%.')
key(f,[(teal,'o','Trained head products'),(gold,None,'Rotated keys, 999 draws per head')])
edges=np.logspace(-4,2,25)
for b,ax in enumerate(panels(f)):
    a=spec[spec.block==b].lambda_raw.values
    share=heads[heads.block==b].top1_share.median()
    z=null[f'b{b}'].ravel()
    assert min(a.min(),z.min())>=edges[0] and max(a.max(),z.max())<=edges[-1]
    for v,c,m in [(z,gold,None),(a,teal,'o')]:
        d=np.histogram(v,bins=edges,density=True)[0]
        ax.loglog(np.sqrt(edges[1:]*edges[:-1]),np.where(d>0,d,np.nan),marker=m,ms=4.2,lw=1.8,color=c)
    ax.set_title(f'Block {b}     /     {share:.1%} in the top mode',size=11.5,pad=7)
    ax.grid(which='major',alpha=.45,color=gray)
    ax.set(xlim=(1e-4,1e2),ylim=(1e-5,2e2),yticks=[1e-4,1e-2,1,100])
    if b%2==0:ax.set_ylabel(r'Density $\rho_+(\lambda)$')
    if b>=2:ax.set_xlabel(r'$\lambda=\sigma^2(M_h)$')
caption(f,'Each panel pools four heads with 32 positive modes each. The other 96 modes per head form a 75% mass at zero.',
        'Each histogram integrates to one over positive modes. The top share is the median of the four heads’ largest λ / total λ.')
finish(f,'Shakespeare_QK_density.png')

f=page(2,'02   /   Alignment','Every head exceeds all 999 of its controls',
       r'Rotating the key coordinates preserves the individual $W_Q$ and $W_K$ spectra while changing their relative orientation.')
key(f,[(teal,'o','Step 24,000'),(ink,'x','Step 19,500'),(gold,None,'Central 95% of rotated energies at step 24,000')])
ax=f.add_axes([.095,.32,.843,.395])
x=np.arange(16)
for b in range(4):
    if b%2==0:ax.axvspan(b*4-.5,b*4+3.5,color='#F1F6F7')
    ax.text(1.5+b*4,3.58,f'Block {b}',ha='center',weight='bold',size=12)
ax.axhline(1,color=body,lw=.9,ls='--')
ax.vlines(x,heads.null_energy_ratio_lo,heads.null_energy_ratio_hi,color=gold,lw=5)
ax.scatter(x+.085,alt.energy_ratio,color=ink,marker='x',s=45,zorder=4)
ax.scatter(x-.085,heads.energy_ratio,color=teal,s=55,zorder=3)
ax.set(xticks=x,xticklabels=[f'H{i%4}' for i in x],ylim=(.5,3.8),xlim=(-.5,15.5),ylabel='Energy / expected rotated energy')
ax.grid(axis='y',alpha=.5,color=gray)
f.text(.064,.235,r'Energy is $\|M_h\|_F^2=\sum_i\lambda_i$. For a random orthogonal rotation, the mean is $\|W_{Q,h}\|_F^2\,\|W_{K,h}\|_F^2/32$.',size=12)
f.text(.064,.19,f'Trained heads span {heads.energy_ratio.min():.2f}–{heads.energy_ratio.max():.2f}× that mean. The median is {heads.energy_ratio.median():.2f}× at step 24,000 and {alt.energy_ratio.median():.2f}× at step 19,500.',color=body,size=11)
caption(f,'The result supports Q–K alignment in this checkpoint. Both steps come from the same training trajectory.',
        'Each head has a one-sided Monte Carlo p of 0.001 under this rotation test. Attention probabilities also depend on the input.')
finish(f,'Shakespeare_QK_alignment.png')

f=page(3,'03   /   Tail estimates',f'Slope_MP places {ns} of the 16 heads below 2',
       f'WWFit places {nm} below 2. Each method selects its own tail from 32 positive eigenvalues per head.')
key(f,[(red,'o','WWFit / MLE'),(blue,'o','Slope_MP'),(gold,'x','Median Slope_MP for 64 rotations per head')])
ax=f.add_axes([.094,.357,.846,.363])
for b in range(4):
    if b%2==0:ax.axvspan(b*4-.5,b*4+3.5,color='#F1F6F7')
    ax.text(1.5+b*4,3.3,f'Block {b}',ha='center',weight='bold',size=12)
ax.axhline(2,color=body,ls='--',lw=1)
ax.vlines(x,heads.slope_alpha,rn.slope_alpha,lw=1.6,color='#CBAC87')
ax.scatter(x-.13,heads.mle_alpha,c=red,s=41,zorder=3)
ax.scatter(x,heads.slope_alpha,c=blue,s=43,zorder=4)
ax.scatter(x,rn.slope_alpha,c=gold,s=47,marker='x',zorder=3)
ax.set(xticks=x,xticklabels=[f'H{i%4}' for i in x],xlim=(-.5,15.5),ylim=(1,3.5),ylabel=r'Fitted tail exponent $\alpha$')
ax.grid(axis='y',color=gray,alpha=.5)
for i,(label,c,v,n) in enumerate([('WWFit / MLE',red,'mle',0),('Slope_MP',blue,'slope',1)]):
    y=.267-i*.046
    k=heads[v+'_k']
    f.text(.075,y,label,weight='bold',color=c,size=11)
    f.text(.24,y,f"Median α   {heads[v+'_alpha'].median():.3f}         Tail size   {k.min()}–{k.max()}         Median of rotated head medians   {rn[v+'_alpha'].median():.3f}",size=11)
caption(f,f'Slope_MP gives a lower α than the corresponding rotation median in {nshift} heads. Rotated products also often fall below 2.',
        'The small tails make these descriptive fits. Neither a power law nor overfitting follows from the fitted exponent alone.')
finish(f,'Shakespeare_QK_alpha.png')

f=page(4,'04   /   Block sums','Summing heads changes the spectrum',
       r'For the full projections, $W_Q^{\mathsf{T}} W_K=\sum_h M_h$. Each head applies its own softmax, so this sum is a diagnostic.')
key(f,[(teal,None,'Trained sum'),(gold,None,'Rotated median with pointwise 95% interval')])
for b,ax in enumerate(panels(f)):
    d=bands[bands.block==b]
    row=sums[sums.block==b].iloc[0]
    ax.fill_between(d['mode'],d.lower,d.upper,color='#F6DBAF',lw=0)
    ax.semilogy(d['mode'],d['median'],c=gold,lw=1.7)
    ax.semilogy(d['mode'],d.observed,c=teal,lw=1.9)
    ax.grid(color=gray,alpha=.5)
    ax.set(xlim=(1,128),ylim=(1e-12,1e3),xticks=[1,32,64,96,128],yticks=[1e-10,1e-6,1e-2,1e2])
    ax.set_title(f'Block {b}    /    MLE {row.mle_alpha:.2f}  (k={row.mle_k})    Slope_MP {row.slope_alpha:.2f}  (k={row.slope_k})',size=10.2,pad=7)
    if b%2==0:ax.set_ylabel(r'$\lambda=\sigma^2$')
    if b>=2:ax.set_xlabel('Descending rank')
caption(f,'All 128 modes are shown. The two estimators select different tail sizes k, which contributes to the gap in α.',
        'For the four sums, the Slope_MP medians across 64 rotations range from 1.31 to 1.37. Low exponents persist after rotation.')
finish(f)
pdf.close()
text=['## Shakespeare query–key spectra','', 'Five native AdamW seeds were ranked by validation perplexity. Seed 1340 won at step 24,000.',
      '', '| Block | Median leading share | Energy / rotation mean | Median WWFit | Median Slope_MP |','|---|---:|---:|---:|---:|']
for b,d in heads.groupby('block'):
    text.append(f'| {b} | {d.top1_share.median():.1%} | {d.energy_ratio.median():.2f} | {d.mle_alpha.median():.3f} | {d.slope_alpha.median():.3f} |')
text+=['','The 16 head products each have 32 positive modes. Interpret tail fits descriptively. The four full block sums are separate diagnostics.',
       '',f'Both methods returned finite exponents for {allfits[["mle_alpha","slope_alpha"]].dropna().shape[0]} of 120 matrices across the two checkpoints.']
(out/'summary.md').write_text('\n'.join(text)+'\n')
