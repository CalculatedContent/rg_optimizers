"""Render a per-rank PDF and the single rank figures from the checked CSVs."""
import io,os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from pypdf import PdfReader,PdfWriter,Transformation
import plot_ecs as plot
from matplotlib import font_manager
for alias,weight in [('body','normal'),('bold','bold')]:
    fm.registerFont(TTFont(alias,font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight=weight))))
W,H=612,792
out=PdfWriter()
ink='#142943'
slate='#455E72'
blue='#124D94'
green='#138575'
ranklist=[16,1,2,4,8,12,24,32,48,64,96,128,192,256]
means=pd.read_csv('combined/means.csv')
mix=pd.read_csv('combined/mixing.csv')
modes=plot.load('occupations.csv')
labels=[('MNIST','FC1'),('MNIST','FC2'),('Fashion','FC1'),('Fashion','FC2')]
def start(section):
    global mem,c
    mem=io.BytesIO()
    c=canvas.Canvas(mem,pagesize=(W,H))
    text(24,771,section,9,blue,'bold')
    text(587,771,'FROZEN  MLPs     /     %02d'%(len(out.pages)+1),8.5,slate,'bold',True)
    line(762)
    line(39)
    text(24,23,'AdamW    /    Epoch 120    /    Seeds 33001 and 33002    /    10,000 test images per dataset',8,slate)
    text(587,23,'GitHub run 50951011296',8,blue,'bold',True)
    c.linkURL('https://github.com/CalculatedContent/rg_optimizers/actions/runs/50951011296',(445,15,590,36),relative=0)
def line(y):
    c.setLineWidth(.7)
    c.setStrokeColor(HexColor('#C8D5DE'))
    c.line(24,y,588,y)
def text(x,y,s,size=10,color=ink,font='body',right=False):
    c.setFont(font,size)
    c.setFillColor(HexColor(color))
    assert fm.stringWidth(s,font,size)<=(x-18 if right else W-x-17),s
    (c.drawRightString if right else c.drawString)(x,y,s)
def table(top,headers,rows,xs,high=2):
    for i,(vals,bold) in enumerate([(headers,True)]+[(row,False) for row in rows]):
        y=top-18*i
        if bold or i%2==0:
            c.setFillColor(HexColor('#E5EEF7' if bold else '#F3F7FA'))
            c.rect(24,y-5,564,18,fill=1,stroke=0)
        for j,(x,v) in enumerate(zip(xs,vals)):
            text(x,y,str(v),8.6 if bold else 9,blue if j==high else ink,'bold' if bold or j==high else 'body',j>0)
def finish(top=753):
    c.showPage()
    c.save()
    pg=PdfReader(mem).pages[0]
    pl=PdfReader(buf).pages[0]
    scale=574/float(pl.mediabox.width)
    pg.merge_transformed_page(pl,Transformation().scale(scale).translate(19,top-float(pl.mediabox.height)*scale))
    out.add_page(pg)
def capture(fig,f):
    global buf
    buf=io.BytesIO()
    fig.savefig(buf,format='pdf',facecolor='white')
    if f!='ecs_occupations.png' or plot.RANK==16:
        fig.savefig(f,facecolor='white')
    plt.close(fig)
plot.save=capture
rank=plot.load('ranks.csv')
start('01   /   Single-layer test error')
plot.plot_error(rank[rank.layer.isin(plot.LAYERS)&rank['rank'].isin(ranklist)])
text(24,229,'How much rank preserves validation performance?',13,ink,'bold')
text(24,211,'First sampled rank within 0.25 percentage points of the full model’s mean validation error.',10,slate)
w=pd.read_csv('combined/validation_ranks.csv').set_index(['dataset','layer','method'])
rows=[]
for d,l in labels:
    a=w.loc[d,l,'svd']
    b=w.loc[d,l,'rotate']
    rows.append([plot.TITLES[d]+'  '+l,int(a['rank']),int(b['rank']),f'{a.test_error_pct:.3f}%',f'{b.test_error_pct:.3f}%',f'{b.dense_error_pct:.3f}%'])
table(187,['Dataset and layer','SVD rank','Rotated rank','SVD error','Rotated error','Full error'],rows,[30,236,335,411,509,579])
text(24,89,'Test error is measured at each method’s selected rank. Both axes use log scales.',9.5,slate)
text(24,72,'Each seed contributes equally after averaging three fits. With two model seeds, bands are descriptive.',9.3,slate)
text(24,55,'Page 2 shows joint fits. Pages 3–16 cover all 14 ranks. Page 17 checks initialization and natural occupations.',9.3,slate)
finish()
start('02   /   Joint compression and experiment design')
plot.plot_error(plot.matched_joint(rank),joint=True)
text(24,406,'Fitting the retained subspace',13,ink,'bold')
for i,s in enumerate([
    'We froze each 784 → 256 → 256 → 10 ReLU network. In W = UΣVᵀ, we replaced W with WVQQᵀVᵀ,',
    'where Q has r orthonormal columns in the 256-dimensional thin right singular basis. FC1 excludes',
    'the 528 null directions. Joint fits optimize both projectors together, starting from truncated SVD.',
    'Each fit used 8,192 training examples and 96 steps of teacher KL minimization at temperature 2.',
    'We re-orthogonalized by QR and selected the best validation error across seven saved steps,',
    'breaking ties by cross-entropy. Test examples played no part in fitting or selection.',
    'Single-layer fits tried two starting allocations. The no-crossing control permits directions on both',
    'sides of the Slope-MP cutoff while preventing rotations between the two sectors. Low entropy ranks',
    'the original right vectors by Shannon entropy. Activation-aware SVD projects the pre-bias output',
    'onto the leading second-moment directions estimated from all 55,000 training images.']):
    text(24,385-15*i-9*(i>=3)-9*(i>=6),s,9.7,slate)
text(24,199,'Reading the occupation curves',13,ink,'bold')
for i,s in enumerate([
    'For each seed, D is the average of three fitted projectors. The plotted pᵢ = Dᵢᵢ measures how much',
    'of the original singular vector i the fit retains. Its horizontal coordinate is the raw λᵢ = σᵢ².',
    'The natural occupations are the eigenvalues of D. They have no unique pairing with the original λᵢ.',
    'Both spectra sum to r. Natural occupations are provided separately in the data bundle.',
    'The orange step is the rank-r SVD boundary. The dashed green line marks the geometric mean',
    'of the two Slope-MP boundaries. These cutoffs generally differ. Points use each seed’s own λᵢ.',
    'This is a variational subspace calculation. It does not estimate independent doubles or triples.']):
    text(24,178-16*i-8*(i>=4),s,9.6,slate)
finish()
for r in ranklist:
    start('03   /   Mode occupations     •     Rank '+str(r)+' of 256')
    plot.RANK=r
    plot.plot_occupations(modes)
    text(24,229,'Test error and share of occupation outside each boundary',12.8,ink,'bold')
    rows=[]
    for d,l in labels:
        a=means[(means.dataset==d)&(means.layer==l)&(means['rank']==r)].set_index('method')
        b=mix[(mix.dataset==d)&(mix.layer==l)&(mix['rank']==r)&(mix.method=='rotate')]
        rows.append([plot.TITLES[d]+'  '+l]+[f'{a.loc[m,"test_error_pct"]:.3f}%' for m in ['svd','rotate','block']]+[f'{100*b[v].mean():.2f}%' for v in ['fraction_beyond_rank','fraction_beyond_mp']])
    table(204,['Dataset and layer','SVD','Rotated','No crossing','Past rank r','Past Slope-MP'],rows,[30,213,294,389,473,580])
    text(24,105,'The last two columns give the fraction of the rotated projector trace outside the top r singular modes',9.4,slate)
    text(24,90,'and outside the fitted power-law tail, respectively. Each fraction uses the cutoff for its own seed.',9.4,slate)
    text(24,66,'The purple curve uses only the SVD start. The blue curve selects between two starts on validation data.',9.4,slate)
    text(24,51,'The table uses the two-start fits. Page 17 checks how the starting subspace affects the result.',9.4,slate)
    finish()
start('04   /   Validation of the occupation curves')
text(24,730,'How much does the starting subspace matter?',17,ink,'bold')
text(24,706,'The second start at rank 16 swaps two leading directions for the first two modes just beyond the',10,slate)
text(24,690,'Slope-MP boundary. We repeated the same fitting procedure using only the ordinary SVD start.',10,slate)
text(24,663,'Rank 16    /    Occupation of those two modes and resulting test error',12,ink,'bold')
cmp=pd.read_csv('combined/initialization_check.csv')
cmp=cmp[cmp['rank']==16].groupby(['dataset','layer']).mean(numeric_only=True)
rows=[]
for d,l in labels:
    b=cmp.loc[d,l]
    rows.append([plot.TITLES[d]+'  '+l,f'{b.first_two_two_starts:.4f}',f'{b.first_two_svd_start:.4f}',f'{b.test_error_pct_two_starts:.3f}%',f'{b.test_error_pct_svd_start:.3f}%'])
table(636,['Dataset and layer','p, two starts','p, SVD start','Error, two starts','Error, SVD start'],rows,[30,252,348,461,579])
text(24,538,'The narrow peaks at this boundary depend on initialization. They do not independently identify',10,slate)
text(24,522,'important bulk modes. The large FC1 gain over the unrotated SVD persists with either start.',10,slate)
text(24,488,'How reproducible are the fitted directions?',14,ink,'bold')
text(24,466,'The ordered eigenvalues of D measure agreement among three fitted subspaces at rank 16.',10,slate)
text(24,450,'Values near one indicate directions that the three fits have in common. Each curve averages two seeds.',9.9,slate)
fig,axs=plt.subplots(1,2,figsize=(10.6,4.45))
fig.subplots_adjust(left=.115,right=.96,bottom=.21,top=.78,wspace=.22)
for ax,ds in zip(axs,plot.DATASETS):
    for name,ls,color in [('FC1','-','#124D94'),('FC2','--','#CC5705')]:
        tab=pd.read_csv('combined/natural.csv')
        sel=tab[(tab.method=='rotate')&(tab.layer==name)&(tab.dataset==ds)&(tab['rank']==16)]
        ns=sel.groupby('index').occupation.mean()
        ax.step(ns.index[:48],ns.values[:48],label=name,where='mid',color=color,linestyle=ls,lw=2.4)
    ax.set(xlim=(.5,48.5),ylim=(-.035,1.035),xlabel='Natural orbital index')
    ax.set_xticks([1,8,16,24,32,40,48])
    ax.grid(alpha=.2)
    ax.set_title(plot.TITLES[ds],loc='left',fontweight='bold')
axs[0].set_ylabel('Natural occupation')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2)
capture(fig,"ecs_natural.png")
text(24,178,'Only the first 48 values are shown. A mean of three rank-16 projectors has rank at most 48.',9.5,slate)
text(24,148,'Interpretation',12,ink,'bold')
text(24,128,'A mode can have intermediate occupation in the original singular basis even if all three fits retain',10,slate)
text(24,112,'exactly the same subspace. The natural spectrum separates that effect from differences between fits.',10,slate)
text(24,71,'Initialization control on GitHub Actions    /    50951567704',10,blue,'bold')
c.linkURL('https://github.com/CalculatedContent/rg_optimizers/actions/runs/50951567704',(20,60,490,87),relative=0)
finish(440)
out.add_metadata({'/Title':'Variational ECS | MNIST and Fashion-MNIST','/Subject':'Rank sweeps and singular mode occupation curves'})
out.write('Variational_ECS_MLP.pdf')
