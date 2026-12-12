"""Regenerate the report from the inspected tabular results and figures."""
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit, ImageReader
from pathlib import Path
import os
D=Path('.')
D.mkdir(parents=True,exist_ok=True)
reg=Path('/usr/share/fonts/truetype/artifacts/inter')
def font(name,f):
    pm.registerFont(TTFont(name,str(f)))
dv=Path('/usr/share/fonts/truetype/dejavu')
font('Body',reg/'Inter_400Regular.ttf' if reg.exists() else dv/'DejaVuSans.ttf')
font('Bold',reg/'Inter_700Bold.ttf' if reg.exists() else dv/'DejaVuSans-Bold.ttf')
font('Math',dv/'DejaVuSans.ttf')
ink='#152E46';muted='#476079';em='#00766D'; pale='#E7F4F0'; soft='#F1F5F8';rule='#CFDDE4';white='#FFFFFF';blue='#334F9A'
W,H=640,870
L=41
width=W-2*L
pdf=canvas.Canvas(str(D/'MSD_cutoffs_and_attention.pdf'),pagesize=(W,H),pageCompression=1)
pdf.setTitle('WeightWatcher • Spectral cutoffs and attention')
pdf.setAuthor('WeightWatcher research')
page=0
def rect(x,y,w,h,color):
    pdf.setFillColor(HexColor(color));pdf.rect(x,H-y-h,w,h,stroke=0,fill=1)
def text(x,y,t,sz=11,f='Body',col=ink,right=False):
    pdf.setFont(f,sz);pdf.setFillColor(HexColor(col))
    if 'ᵀ' in t:f='Math';pdf.setFont(f,sz)
    (pdf.drawRightString if right else pdf.drawString)(x,H-y,t)
def start(section,title,deck):
    global y,page
    if page:
        print(page,round(y,1),'free',round(821-y,1))
        pdf.showPage()
    page+=1
    pdf.bookmarkPage('pg'+str(page));pdf.addOutlineEntry(title,'pg'+str(page))
    rect(L,25,25,3,em);text(L+34,30,'WEIGHTWATCHER     /     SPECTRAL ESTIMATION',9,'Bold',em)
    text(W-L,30,section.upper(),9,'Bold',muted,True)
    text(L,69,title,23,'Bold')
    assert pm.stringWidth(title,'Bold',23)<width+1,title
    y=84
    para(deck,size=11.6,color=muted,space=11)
    rect(L,832,width,.85,rule)
    text(L,850,'WEIGHTWATCHER     /     MNIST AND TINY SHAKESPEARE',8.3,'Bold',muted)
    text(W-L,850,f'10 DEC 2026       •       {page:02d}',8.3,'Bold',em,True)
def para(t,size=10.9,color=ink,space=9,f='Body'):
    global y
    if 'ᵀ' in t: f='Math'
    for l in simpleSplit(t,f,size,width):
        text(L,y+size,l,size,f,color)
        y+=size*1.41
    y+=space
def cap(t):para(t,9.5,muted,10)
def head(t):
    global y
    text(L,y+14,t,13.3,'Bold',em)
    y+=21
def eq(t):
    global y
    rect(L,y,width,29,pale);text(L+12,y+18.8,t,11.7,'Math',em)
    assert pm.stringWidth(t,'Math',11.7)<width-22,t
    y+=38
def table(rows,ws,h=22,sz=10.1):
    global y
    ws=[width*k/sum(ws) for k in ws]
    for j,row in enumerate(rows):
        rect(L,y,width,h,ink if j==0 else soft if j%2 else white)
        x=L
        for k,(t,w) in enumerate(zip(row,ws)):
            f='Bold' if (j==0 or k==0) else 'Body'
            col=white if j==0 else ink
            s=min(sz,sz*(w-13)/max(pm.stringWidth(t,f,sz),.01))
            if s<8.25: print('small',t,round(s,1))
            text(x+7 if k==0 else x+w-7,y+h*.5+s*.35,t,s,f,col,right=k>0);x+=w
        y+=h
    rect(L,y,width,.7,rule);y+=11
def fig(name,frac=1):
    global y
    img=ImageReader(f'figures/{name}.png')
    w=width*frac
    a,b=img.getSize();h=w*b/a
    pdf.drawImage(img,(W-w)/2,H-y-h,w,h)
    y+=h+6

import pandas as pd
import numpy as np
def read(f):return pd.read_csv(f+'.csv')
def link(label,url):
    global y
    text(L,y+10,label,10.2,'Bold',blue)
    pdf.linkURL(url,(L,H-y-13,L+min(width,pm.stringWidth(label,'Bold',10.2)),H-y+1),relative=0)

    y+=18
def formula(t,size=13):
    import io
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties
    global y
    buf=io.BytesIO()
    from matplotlib import rc_context
    with rc_context({'savefig.facecolor':pale,'figure.facecolor':pale}):
        math_to_image('$'+t+'$',buf,prop=FontProperties(size=size),dpi=290,format='png',color=em)
    buf.seek(0);img=ImageReader(buf)
    a,b=img.getSize();w,h=a*72/290,b*72/290
    assert w<width-28,t
    box=max(h+13,31)
    rect(L,y,width,box,pale)
    pdf.drawImage(img,L+(width-w)/2,H-y-(box+h)/2,w,h,mask='auto')
    y+=box+10


tags=['sgdm','long','adamw']
labels=['SGDM 20k','SGDM 100k','AdamW 20k']
s=read('storage');r=read('ranks');d=read('metrics')
op=read('product');cp=read('compact')
assert len(s)==105 and len(d)==309 and len(op)==120 and len(r)==360 and cp.different_padded.sum()==0
start('01   /   FOLLOW-UP','What the exponent can tell us','Fifteen Tiny Shakespeare checkpoints, 30 MNIST replicas and controlled random matrices give separate tests of the tail exponent, the cutoff and the accuracy retained after truncation.')
fig('gap')
cap('Near two means the fourth-order multiplicative spectral deformation estimate α₄ lies in [1.90, 2.10]. The absolute gap compares the classical WW power-law rank with the independent ERG rank. The reference SGDM group includes the original pilot.')
head('Only two of 76 near-two projections have identical ranks')
rows=[['Checkpoint','Near two','Of these, Q/K','Median gap, near','Median gap, rest']]
for t,l in zip(tags,labels):
    q=r.query('tag==@t')
    gap=(q.ww-q.erg).abs()
    rows.append([l,f'{q.near.sum()} / 120',str((q.near&q.qk).sum()),f'{gap[q.near].median():.0f}',f'{gap[~q.near].median():.0f}'])
table(rows,[1.45,1.12,1.2,1.6,1.55],h=21)
para('We truncated each exact-match matrix alone, leaving every other parameter unchanged. K2 in SGDM 20k seed 1340 had α₄ = 1.977 and rank 59. It changed 124 decisions and lost four correct answers. Q1 in SGDM 100k seed 1344 had α₄ = 1.901 and rank 69. It changed 258 decisions and lost 17 correct answers.')
cap('All new Shakespeare comparisons score 55,769 test targets in the final 5% of the text. The earlier K2 result of 112 changes used the validation split. The same test text and five seed IDs recur across the three training conditions.')
head('Recommended use in WeightWatcher')
para('Report the exponent, cutoff stability and ERG gap separately. For attention compression, the strongest approach in this experiment was to factor the score operator per head and distribute modes across heads. It halved Q/K storage while keeping mean accuracy within 0.008 points of the reference for both SGDM cohorts.',color=em,f='Bold')
start('02   /   ESTIMATION','When can we locate a tail onset?','Fit the random part first. For each candidate rank k, fit the remaining M − k smallest eigenvalues to three possible Marchenko–Pastur backgrounds. Compare fits on a common CDF scale without histogram bins.')
fig('holdout')
head('Three possible random backgrounds')
para('With M ≤ N, the first background uses the original aspect M/N. The second uses (M − k)/N. The third conditions the original law on retaining its lowest (M − k)/M fraction. Each candidate has its own mean scale. The smallest two-sided KS difference gives a provisional cutoff.')
para('The diagnostic first checks compatibility with an entire white spectrum. It reports a sharp candidate only if the fitted bulk and tail both pass discrepancy checks and nearby bulk fits imply a reasonably narrow range of ranks. The tolerance choices are exploratory. A rejected sharp fit leaves the onset unresolved.')
head('A fresh check with varying fractions and five exponents')
table([['Family','Draws','Sharp calls','Rank MAE, WW','Rank MAE, bulk'],['Sharp','400','183','36.67','1.56'],['Smooth covariance','400','20','—','—'],['Lognormal covariance','400','4','—','—'],['White','400','0','—','—']],[1.8,.8,1,1.28,1.33],h=20)
cap('Rank errors compare identical accepted sharp cases. Those generators deliberately match the three bulk families. Other families have no planted hard onset. The partial coverage is essential. Across all 400 lognormal draws, 64 had α₄ near two despite having no asymptotic Pareto law.')
para('Across the 400 sharp trials the hybrid exponent had mean absolute error 0.173 versus 0.178 for WW. On 396 smooth draws that passed the white-screen stage, the simple α₄ filter did best at 0.242 versus 0.254 for the hybrid and 0.442 for WW.',size=10.4,color=em)
start('03   /   RANK SELECTION','The sharp model can fail on MNIST','In 1,350 controlled spectra with a known hard onset, the three-family lower fit had mean rank error 2.67 compared with 36.95 for WW. Trained matrices revealed the limits of this favorable test.')
head('The SETOL benchmark is a useful rejection test')
para('For FC1 at learning rate 0.32, none of the five near-two matrices passed the new bulk adequacy check. When forced to issue a cutoff, the lower fit gave a median absolute ERG gap of 96 modes compared with 9 for WW. The table shows the consequences of forcing this rule on both hidden layers.')
t=read('mnist_bulk').query('lr==0.32')
rows=[['Rule','FC1','FC2','Changed / 10k','Δ points','KL, nats']]
for k,l in [('WW','WW'),('ERG','ERG'),('lower','Forced lower fit'),('joint','Joint bulk and tail fit')]:
    q=t[t.method==k].mean(numeric_only=True)
    rows.append([l,f'{q.k1:.1f}',f'{q.k2:.1f}',f'{q.changed:.1f}',f'{q.delta_pp:+.3f}',f'{q.kl:.5f}'])
table(rows,[2,.79,.79,1.44,1.02,1.06],h=21)
cap('Mean of five seeds. A positive Δ points is an accuracy gain relative to the full model. KL compares the complete predictive distributions, with the original model as reference. Smaller is better.')
head('Why a sharp cutoff should remain optional')
para('An independent stress test kept the upper Pareto law and varied the random background. With log-variance standard deviation 0.5, the mean absolute error of the lower cutoff rose to 19.66 on square matrices and 45.97 on FC1-shaped matrices. A flexible bulk fit cannot recover a unique physical boundary by assumption.')
formula(r'\frac{1}{k}\sum_{i=1}^{k}\log(\lambda_i/\bar{\lambda})=\log(\lambda_k/\bar{\lambda})+\frac{1}{\widehat{\alpha}_{\rm raw}(k)-1}',14)
para('For a fixed prefix and the usual unbounded Pareto MLE, this is an algebraic identity. At raw slope two, a zero retained trace-log additionally requires the lower eigenvalue to be 1/e times the full mean. The fourth-order estimate is a different quantity. Substituting it into this identity would make the ERG test invalid.')
head('A practical output convention')
para('If a white Gaussian matrix of the same size can plausibly explain the whole spectrum, withhold α. For a supported sharp candidate, report the range of competing ranks and the corrected conditional slope. Otherwise report the exploratory MSD slope and leave the starting rank unset. Keep the standard WW count for comparison and evaluate its truncation separately.')
cap('The candidate slope is 1 + (k − 2) divided by the sum of log excesses, with the added 1 outside the quotient. Its bias correction assumes a fixed number of independent Pareto draws. Data-dependent thresholds and correlations weaken that justification.')
start('04   /   TEST ON GITHUB','Can a short-fit penalty rescue WW?','We kept the original clipping choice and penalized the WW discrepancy D by half an empirical CDF step, 1/(2n), where n is the fitted count. This is a regularizer. It has no confidence-level interpretation.')
fig('matched')
cap('The original WW selection for all eight Q and K projections sets the total rank budget. The comparison methods redistribute this exact total within each model. The rank budget for a particular model may exceed the storage break-even point for separate matrix factorizations.')
head('Mean predictive KL at the same total Q and K rank')
rows=[['Allocation']+labels]
for k,l in [('ww','WW'),('half','Half step'),('full','Full step'),('erg','ERG proportions'),('energy','Largest squared singular values'),('uniform','Equal ranks')]:
    rows.append([l]+[f'{d[(d.tag==t)&(d.group=="matched")&(d.method==k)].kl.mean():.6f}' for t in tags])
table(rows,[2.8,1.25,1.25,1.25],h=19.2)
para('The half step helped the SGDM models, especially at 20,000 updates. On AdamW, uniform allocation had much lower mean divergence. On synthetic separated spectra the penalty increased average onset error for both shapes. A penalty can prevent an expensive short fit without identifying the correct tail start.')
cap('Averaging the near-two interventions alone would hide a change of layer type. Eight AdamW matrices qualify and all are MLP projections. Seed 1343 has no qualifying layer. That seed contributes to all-Q/K comparisons but has no near-two intervention.')


start('05   /   COMPACT MODELS','Factor the attention score directly','For a head with weight rows Q and K, the score before masking is XQᵀKXᵀ divided by √32. The matrix QᵀK is unchanged under reciprocal changes of basis in Q and K. We can compress this operator directly.')
fig('compression')
cap('The 16 head operators compete for 256 singular modes. The raw product method had lower predictive KL than every tested separate-Q/K allocation at this storage on all 15 checkpoints. On two checkpoints an activation-weighted product variant improved on it. This is an exploratory comparison.')
formula(r'B_h=Q_h^\top K_h=U_h S_h V_h^\top,\qquad Q_h^\prime=S_{h,r}^{1/2}U_{h,r}^\top,\quad K_h^\prime=S_{h,r}^{1/2}V_{h,r}^\top',12)
para('Keep the largest 256 singular values pooled across heads, placing their square roots in both factors. A retained pair of vectors costs 256 scalars. Equal cost per mode makes this allocation optimal for the sum of squared Frobenius errors across head operators. It need not minimize task loss. The attention denominator remains √32.')
head('Test results for the stored, variable-width models')
rows=[['Training','Full accuracy','Compact','Δ points','Changed','Δ CE']]
for t,l in zip(tags,labels):
    q=cp[cp.tag==t].mean(numeric_only=True)
    rows.append([l,f'{100*q.full_correct/q.targets:.3f}%',f'{100*q.correct/q.targets:.3f}%',f'{q.delta_pp:+.4f}',f'{q.different_full:,.1f}',f'{q.delta_ce:+.6f}'])
table(rows,[1.45,1.25,1.1,.96,1,.97],h=20)
para('Q/K storage falls from 131,072 to 65,536 scalars. Total unique weights fall from 804,096 to 738,560, a reduction of 8.15%. Reduced-width and padded implementations agreed on all 836,535 test decisions. The full and compressed models still differ.',size=10.4,color=em)
cap('Seed 1340, SGDM 20k, gives exactly 28,720 correct test answers before and after compression, with 199 predictions changed. Reported storage excludes metadata. No inference speedup was measured.')
start('06   /   REPRODUCTION','What was measured and verified','The cutoff plan was committed before the transfer comparisons. The MP family search, estimator screen and operator compression are exploratory analyses. These test results support an empirical comparison on this architecture.')
head('What happens if a fitted tail sets the product rank?')
para('Within each block, pool the 32 nonzero singular values of each of four score operators. Fitting their squares measures the product Gram spectrum. Fitting the singular values themselves measures the pooled Gram spectrum of balanced head factors. Both differ from fitting a single stacked Q or K.')
rows=[['Product rank rule']+labels]
for k,l in [('score_ww','Product Gram, WW'),('balanced_ww','Balanced, WW'),('balanced_erg','Balanced, ERG'),('pooled256','Largest 256'),('pooled384','Largest 384')]:
    row=[l]
    for t in tags:
        q=op[(op.tag==t)&(op.method==k)]
        row.append(f'{q.units.mean():.0f}  /  {q.changed.mean():,.0f}')
    rows.append(row)
table(rows,[1.9,1.3,1.3,1.3],h=19.6)
cap('Each cell gives mean retained operator modes / changed decisions, rounded. Budgets differ in this table. Applying WW directly to these pooled spectra is a stress test. Even an invariant spectral object can yield an unstable hard cutoff.')
head('Scope of the checks')
para('GitHub Actions reran the planned scoring on 360 projections and 309 interventions. Independent local recomputation matched every saved test decision, target and rank. The ten added checkpoints matched the recorded validation counts. The historical SGDM 100k test count for seed 1341 exceeded our NumPy count by one. Its loss differed by less than 2 × 10⁻⁸ nats. Float64 changed two decisions without closing the count difference. All comparisons use the same local baseline for each model.')
para('The five seeds share the same Tiny Shakespeare split. The 100k runs continue the SGDM trajectories. The upstream project had scored the unmodified models on the test split. This study used the test targets only for scoring. Activation-weighted variants used the first 8,192 training inputs. The α and rank estimators use only weights.')
head('Sources and reproducibility')
url='https://github.com/CalculatedContent/rg_optimizers'
link('Frozen comparison plan and cutoff rules',url+'/blob/a4e4b85e936b5fd50764e08658834cdec9932617/experiments/setol_msd/2026-12-10_replication/extension/PLAN.md')
for name,num in [('Transfer computation, all three jobs',48649522788),('SGDM at 20,000 updates',48641625757),('AdamW at 20,000 updates',45393623223),('SGDM at 100,000 updates',46210513189)]:
    link(name+'    /    GitHub Actions '+str(num),url+'/actions/runs/'+str(num))
link('Original SETOL criterion, Section 6.2','https://arxiv.org/pdf/2507.17912#page=83')
print(page,'free',round(821-y,1))
pdf.save()
