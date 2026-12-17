"""Render the atlas from committed spectra and fit tables, offline."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import json,glob,hashlib,textwrap
import numpy as np,pandas as pd
import matplotlib,fitz
fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
for name,file in [('R','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/(file+'.ttf'))))
ink='#132D42'; sub='#486277'; pale='#E2EAF0'; teal='#007E74'; amber='#BD511B'
colors=['#2360AF',amber,teal]
methods=['MLE','Slope-MP','Silverstein']
root=Path('results')
out=root/'report';out.mkdir(exist_ok=True)
plots=out/'plots';plots.mkdir(exist_ok=True)
df=pd.concat([pd.read_csv(p,dtype={'seed':str},float_precision='round_trip') for p in sorted((root/'fits').glob('part-*.csv'))],ignore_index=True)
keys=['group','seed','stage','block','role']
df=df.sort_values(keys+['method'])
data={}
for p in root.glob('*.jsonl'):
    for l in open(p):
        r=json.loads(l)
        data[tuple(r[k] for k in keys)]=np.array(r['x'])
assert len(df)==3*len(data)==1176 and not df.duplicated(keys+['method']).any()
def bulk(x):
    # Estimate density with equal mass bins in the low 5–35% of the spectrum.
    q=np.quantile(x,np.linspace(.05,.35,7))
    u=np.sqrt(q[:-1]*q[1:])
    v=.05/np.diff(q)
    b,a=np.polyfit(np.log(u),np.log(v),1)
    return -b,np.exp(a),u,v
from functools import lru_cache
def dstat(z):
    U=-np.expm1(-z/z.mean(axis=-1,keepdims=True))
    j=np.arange(z.shape[-1])/z.shape[-1]
    return np.maximum((U-j).max(axis=-1),(j+1/len(j)-U).max(axis=-1))
@lru_cache(None)
def null(h):
    # Exponential log exceedances. Scale cancels after re-estimation.
    return dstat(np.sort(np.random.default_rng(93000+h).exponential(size=(999,h)),axis=1))
def refitted(x,t):
    z=np.log(x[x>t]/t)
    if len(z)<2:return np.nan
    return (1+np.sum(null(len(z))>=dstat(z)))/1000
def hill(x,f):
    t=x[-1-int(np.ceil(f*len(x)))]
    return 1+1/np.log(x[x>t]/t).mean()
df['hill_refit_p']=[refitted(data[tuple(row[k] for k in keys)],row.cut) for _,row in df.iterrows()]
cases={}
extras=[]
for key,g in df.groupby(keys):
    x=data[key]
    assert set(g.digest)=={hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()}
    a,b,s=rows=[g[g.method==m].iloc[0] for m in methods]
    cases[key]=(x,rows)
    beta=bulk(x)[0]
    extras.append(dict(zip(keys,key),beta=beta,**{f'hill_{f}':hill(x,f/100) for f in [10,20,50,80]},below=float(a.cut<=b.edge) if np.isfinite(b.edge) else np.nan,
        shift=b.alpha-a.alpha,change=abs(b.alpha-2)-abs(a.alpha-2),lost=(x<=1e-12*x.max()).sum()))
extra=pd.DataFrame(extras)
df=df.merge(extra,on=keys,validate='many_to_one')
df['near']=(abs(df.alpha-2)<=.1).where(df.alpha.notna())
df['distance']=abs(df.alpha-2)
df.to_csv(out/'measurements.csv',index=False)
df.groupby(['group','stage','block','role','method'])[['alpha','gap','ks','p','rmse','common_ks','common_rmse']].agg(['mean','std','count']).to_csv(out/'seed_statistics.csv')
def txt(x,y,s,size=10,color=ink,font='R',align='left',limit=None):
    s=str(s)
    if limit:size=min(size,limit*size/max(1,pdfmetrics.stringWidth(s,font,size)))
    c.setFont(font,size);c.setFillColor(color)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,842-y,s)
def line(x,y,X,Y,color=pale,w=.6,dash=None):
    c.setStrokeColor(color);c.setLineWidth(w);c.setDash(dash or [])
    c.line(x,842-y,X,842-Y);c.setDash([])
def rect(x,y,w,h,col):
    c.setFillColor(col);c.rect(x,842-y-h,w,h,fill=1,stroke=0)
def para(y,s,size=10,width=515,x=40,lead=15):
    buf=''
    for w in s.split():
        if pdfmetrics.stringWidth(buf+' '+w,'R',size)>width:
            txt(x,y,buf,size);y+=lead;buf=''
        buf=(buf+' '+w).strip()
    txt(x,y,buf,size)
    return y+lead
def head(topic,title,desc):
    global pg
    pg+=1
    rect(0,0,595,5,teal)
    txt(40,32,'WEIGHTWATCHER   /   0.9.3      +      KQ SPECTRAL ATLAS',8,teal,'B')
    txt(555,32,topic.upper(),8,sub,'B','right')
    txt(39,70,title,23,ink,'S',limit=516)
    txt(40,92,desc,9.5,sub,limit=515)
    line(40,107,555,107)
    line(40,803,555,803)
    txt(40,821,'CALCULATED CONTENT     /     '+volume,8,sub,'B')
    txt(555,821,f'{pg:02d}',9,ink,'B','right')
def fmt(a,d=3):
    return f'{a:.{d}f}' if pd.notna(a) and np.isfinite(a) else '—'
def path(x,y,col,w=1,dash=None):
    c.setStrokeColor(col);c.setLineWidth(w);c.setDash(dash or [])
    p=c.beginPath();p.moveTo(x[0],842-y[0])
    for u,v in zip(x[1:],y[1:]):p.lineTo(u,842-v)
    c.drawPath(p);c.setDash([])
def axes(left,top,w,h,x0,x1,y0,y1):
    X=lambda x:left+w*(x-x0)/(x1-x0)
    Y=lambda y:top+h-h*(y-y0)/(y1-y0)
    for lo,hi,F,hor in [(x0,x1,X,True),(y0,y1,Y,False)]:
        delta=max(1,int(np.ceil((hi-lo)/(6 if w>300 else 4))))
        for z in range(int(np.ceil(lo)),int(np.floor(hi))+1,delta):
            u=F(z)
            if hor:
                line(u,top,u,top+h);txt(u,top+h+12,'1' if z==0 else '1e'+str(z),7,sub,'R','center')
            else:
                line(left,u,left+w,u);txt(left-5,u+2,'1' if z==0 else '1e'+str(z),7,sub,'R','right')
    line(left,top+h,left+w,top+h,sub);line(left,top,left,top+h,sub)
    return X,Y
def clip(x,y,w,h):
    c.saveState();p=c.beginPath();p.rect(x,842-y-h,w,h);c.clipPath(p,stroke=0)
def points(x,y,r=1):
    c.setFillColor(ink)
    for u,v in zip(x,y):c.circle(u,842-v,r,stroke=0,fill=1)
def draw(key):
    g,seed,stage,block,role=key
    x,rows=cases[key];a,b,s=rows
    n=len(x);good=[r for r in rows if np.isfinite(r.alpha)]
    source='Shakespeare  /  '+g if n==128 and a.n==128 else ('WikiText-103  /  Modern-29M AdamW' if g=='Modern29M' else 'I-JEPA ViT-H/14  /  ImageNet-'+g.split('-')[1])
    detail=f'{n} × {a.n}    •    '
    if seed!='-':detail+=f'Seed {seed}    •    Step {a.step:,}    •    Validation PPL '+fmt(a.ppl,4)
    else:detail+=f'Encoder layer {block}    •    attention.attention.'+('key' if role=='K' else 'query')+'.weight'
    head(stage if stage!='best' else 'best validation',source+f'   /   L{block} {role}',detail)
    txt(40,128,'01    Log–log survival',11,ink,'B')
    for j,m in enumerate(methods):
        u=288+87*j;line(u,125,u+15,125,colors[j],2,[4,2] if j==1 else None)
        txt(u+19,128,m,7.8,colors[j],'B')
    z=x[x>0];l=np.log10(z)
    low=l.min()
    X,Y=axes(73,144,477,152,low,l.max()+.06,-np.log10(2*n)-.1,.04)
    clip(73,144,477,152)
    path(X(l),Y(np.log10((len(z)-np.arange(len(z))-.5)/n)),ink,1.4)
    for j,r in enumerate(rows):
        if not np.isfinite(r.cut) or r.cut<=0:continue
        t=np.log10(r.cut);mass=np.log10((x>=r.cut).sum()/n)
        u=np.array([t,l.max()])
        path(X(u),Y(mass+(1-r.alpha)*(u-t)),colors[j],1.6,[[5,2],[2,1],[]][j])
        line(X(t),Y(mass),X(t),296,colors[j],.6,[2,2])
    c.restoreState()
    txt(310,321,'Eigenvalue λ = σ²    /    vertical axis P(Λ ≥ λ)',8,sub,'R','center')
    txt(40,339,'Black shows empirical midranks. Lines use slope 1 − α from each cutoff. All positive modes are shown.',8.1,sub,limit=515)
    txt(40,364,'02    Low-spectrum density',10,ink,'B')
    txt(310,364,'03    Upper-tail comparison',10,ink,'B')
    beta,A,u,v=bulk(x)
    X,Y=axes(73,378,192,103,np.log10(u.min())-.2,np.log10(u.max())+.2,np.log10(v.min())-.35,np.log10(v.max())+.35)
    path(X(np.log10(u)),Y(np.log10(A*u**(-beta))),teal,1.3)
    points(X(np.log10(u)),Y(np.log10(v)),2)
    txt(40,510,f'Density vs λ, 5–35% quantiles. Fitted β = {beta:.2f}.',8,sub)
    t=a.common_cut;v=x[x>t];u=np.log10(v/t)
    X,Y=axes(339,378,211,103,0,max(.12,u.max()*1.02),-np.log10(2*len(v))-.12,.05)
    clip(339,378,211,103)
    for j,r in enumerate(rows):
        if np.isfinite(r.alpha):
            w=np.array([0,u.max()])
            path(X(w),Y((1-r.alpha)*w),colors[j],1.3,[[5,2],[2,1],[]][j])
    points(X(u),Y(np.log10(1-(np.arange(len(v))+.5)/len(v))),1.45)
    c.restoreState()
    txt(310,510,f'Survival vs λ / threshold. Same top {len(v)} modes.',8,sub)
    rect(40,526,515,22,ink)
    cols=[('Method',46),('α',157),('Cutoff',213),('k',242),('ERG',277),('Gap',310),('KS',353),('p*',391),('RMSE',438),('KS₁₀',489),('RMSE₁₀',546)]
    for j,(label,u) in enumerate(cols):txt(u,541,label,8,'#FFFFFF','B','right' if j else 'left')
    for i,r in enumerate(rows):
        y=564+i*21
        if i%2==0:rect(40,y-15,515,21,'#F0F5F8')
        txt(46,y,methods[i],8.4,colors[i],'B')
        if not np.isfinite(r.alpha):
            txt(127,y,r.status,8,sub,limit=418);continue
        for (_,u),value in zip(cols[1:],[fmt(r.alpha),f'{r.cut:.3g}',fmt(r.k,0),fmt(r.erg,0),fmt(r.gap,0)]+[fmt(getattr(r,k)) for k in ['ks','p','rmse','common_ks','common_rmse']]):
            txt(u,y,value,8.2,ink,'R','right')
    txt(40,627,'p* conditions on the fitted exponent and threshold. Subscript 10 uses the same upper decile for all fits.',8.2,sub)
    txt(40,653,'Reading this matrix',11,ink,'B')
    best=min(good,key=lambda r:r.common_rmse)
    comment=f'The MLE cutoff is {a.cut/b.edge:.2f}× the fitted MP upper edge ({b.edge:.3g}). Slope-MP shifts α by {b.alpha-a.alpha:+.3f} and retains {int(b.k)} modes versus {int(a.k)} for MLE. ' if np.isfinite(b.edge) else 'Slope-MP did not resolve a bulk edge. '
    comment+=f'{best.method} has the smallest upper-decile log error ({best.common_rmse:.3f} dex). '
    if np.isfinite(s.alpha):
        comment+=f'Silverstein found {int(s.starts)} valid starts with α range width {fmt(s.spread)}. Its population onset is {s.onset:.3g}.'
        if s.bound==True:comment+=' Its estimate hits a bound.'
    else:comment+=f'{sum(x<=x[-1]*1e-12)} modes fall at or below the resolution threshold. Silverstein is unavailable.'
    if b.bound==True:comment+=' Slope-MP hits a bound.'
    end=para(673,comment,9.6,lead=14)
    assert end<747
    txt(40,748,'Hill refit p by cutoff (MLE / Slope-MP / Silverstein)    '+'   /   '.join(fmt(r.hill_refit_p) for r in rows)+f'      •      α at 80% → 10% retained    {hill(x,.8):.2f} → {hill(x,.1):.2f}',8.1,teal,'B',limit=515)
    txt(40,768,'Silverstein lines show the implied Pareto slope at the empirical cutoff. Its population fit uses a different onset.',8,sub,limit=515)
    txt(40,785,'Spectrum SHA-256   '+a.digest[:24]+'     /     '+('Artifact '+str(a.source) if g.startswith(('Muon','Adam','SGDM')) else str(a.source)),7.5,sub,limit=515)
    c.showPage()

def bars(y,subdf,metric,title,seedbars=False):
    txt(40,y,title,11,ink,'B')
    groups=list(subdf.groupby('label',sort=False))
    y+=20
    width=484/len(groups)
    vals=[]
    for label,part in groups:
        for method in methods:
            v=part.loc[part.method==method,metric].dropna().astype(float)
            vals.append((v.mean(),v.std() if len(v)>1 and seedbars else 0))
    top=max([2.1 if metric=='alpha' else .001]+[v+e for v,e in vals if np.isfinite(v)])*1.12
    if metric=='p':top=max(1,top)
    Y=lambda v:y+117*(1-v/top)
    for z in np.linspace(0,top,4):
        line(71,Y(z),555,Y(z));txt(66,Y(z)+3,f'{z:.2f}',7.5,sub,'R','right')
    for i,(label,part) in enumerate(groups):
        X=71+(i+.5)*width
        txt(X,y+131,label,7.8,ink,'B','center',width-2)
        for j in range(3):
            u=X+(j-1)*width*.25
            v,e=vals[i*3+j]
            if not np.isfinite(v):
                txt(u,y+114,'×',8,sub,'B','center');continue
            rect(u-.107*width,Y(v),.214*width,Y(0)-Y(v),colors[j])
            if e:
                line(u,Y(v-e),u,Y(v+e),ink,.9)
                for p in [v-e,v+e]:line(u-3,Y(p),u+3,Y(p),ink,.9)
    if metric=='alpha':line(71,Y(2),555,Y(2),ink,1,[3,2])
def legend():
    for i,m in enumerate(methods):
        u=40+i*115;rect(u,120,12,8,colors[i]);txt(u+18,128,m,9,ink,'B')
    txt(555,128,'×   unavailable',8,sub,'R','right')
def dashboards():
    for g in ['AdamW','SGDM']:
        d=df[df.group==g].copy()
        d['label']='L'+d.block.astype(str)+' '+d.role
        head('Shakespeare   /   seeds 1340–1344',g+' across training seeds','Bars give the mean of available fits. Whiskers give ±1 sample SD across seeds. Dashed lines mark α = 2.')
        legend()
        for j,t in enumerate(['best','final']):
            bars(160+202*j,d[d.stage==t],'alpha','Best validation checkpoint' if not j else 'Final checkpoint',True)
        bars(564,d[d.stage=='final'],'common_rmse','Final checkpoint   /   log survival RMSE, upper decile (dex)',True)
        para(749,'Each seed supplies its own validation minimum. Seed SD measures run-to-run variation. Layers, matrix roles and checkpoint steps never count as independent seeds.',9)
        c.showPage()
    for stage in ['best','final','pretrained']:
        d=df[df.stage==stage].copy()
        d['label']=d.group.str.replace('Muon-','M·',regex=False).replace({'Modern29M':'29M','M·momentum99':'M·mom99'})
        if stage=='pretrained':d['label']=d['label']+' '+d.role
        d=d.sort_values('label')
        for num,metrics in enumerate([[('alpha','Density exponent α'),('common_ks','Common upper-decile KS'),('common_rmse','Common upper-decile log survival RMSE (dex)')],[('abs_gap','Absolute new ERG gap / matrix rank'),('p','Conditional bootstrap p*'),('ks','Own-cutoff KS')]]):
            head('Comparison   /   '+stage,'Fit quality' if num else 'Exponents and tail errors','Means across available matrices. M· labels denote separate Muon schedules. Missing fits change the denominator.' if stage!='pretrained' else 'Means across available encoder blocks by checkpoint and role. See paired results before comparing methods.')
            legend()
            for j,(k,t) in enumerate(metrics):bars(160+202*j,d,k,t)
            para(749,'Small errors indicate closer agreement. p* is descriptive and depends on tail size. ERG uses the fitted population onset for Silverstein. Group bars pool blocks and have no seed whiskers.',9)
            c.showPage()

def section(y,title,body):
    txt(40,y,title,12,teal,'B')
    end=para(y+22,body,10.4,lead=16)
    return end+22
def intro():
    head('Research report   /   17 Dec 2026','When does the bulk change α?','392 key and query matrices    /    1,176 estimator attempts    /    392 MLE, 376 Slope-MP and 285 Silverstein fits')
    y=section(140,'The cutoff matters. Its effect runs in both directions.',
    'In the square Shakespeare matrices, the median low-spectrum density exponent β is 0.55. The square Marchenko–Pastur law predicts 0.5 near zero. Fitting a Pareto law to the upper 80% of these empirical eigenvalues gives a median α of 1.34. Narrow the window to 10% and the median rises to 2.93. Both estimates come from the same weights.')
    y=section(y,'AdamW and SGDM approach 2 at their validation minima.',
    'Across 40 matrices per optimizer, Slope-MP gives median α of 1.92 for AdamW and 1.96 for SGDM. Silverstein gives 1.96 and 1.95. MLE gives 2.79 and 2.16. Here the joint estimators usually move α down. Across the five Muon schedules, best-checkpoint Slope-MP has median 3.01 on 39 converged fits. The target of 2 is a hypothesis throughout.')
    y=section(y,'The closest exponent can miss the upper tail.',
    'On the 285 spectra with three fits, median upper-decile log survival error is 0.175 dex for MLE, 0.233 for Slope-MP and 0.238 for Silverstein. MLE has the smallest error in 146 cases, Slope-MP in 59 and Silverstein in 80. The comparison tests empirical Pareto slopes in sample. Silverstein estimates a population parameter, so this test does not rank its full spectral model.')
    y=section(y,'Where to look first',
    'Pages 2–4 explain the cutoff test, paired comparisons and scoring. Pages 5–12 compare estimates and errors. Pages 13–44 cover AdamW and SGDM seed 1340. Pages 45–60 cover Muon control. Pages 61–84 cover Modern-29M. Pages 85–92 compare the first and last blocks of both I-JEPA checkpoints.')
    y=section(y,'Companion volumes',
    'Volumes 2 and 3 cover seeds 1341–1344 for AdamW and SGDM. Volume 4 covers the four other Muon schedules. Volumes 5 and 6 cover the remaining 30 blocks of I-JEPA 1K and 22K. The index maps each matrix to its PDF and page.')
    assert y<822,y
    c.showPage()
    head('Hypothesis test','Move the cutoff, hold the matrix fixed','A controlled change in the fitted window tests sensitivity without changing training, optimizer or seed.')
    y=section(143,'Square matrices have a distinctive lower edge.',
        'For aspect ratio q = m/n ≤ 1 and bulk scale μ, the MP edges are μ(1 ± √q)². When q = 1, the lower edge reaches zero and density grows as 1 / √λ. That integrable divergence concerns small eigenvalues. A Pareto upper tail with density λ⁻ᵅ requires α > 1. These exponents describe different parts of the spectrum.')
    y=section(y,'Median conditional MLE by fraction retained',
        'For each fraction f, take h = ceil(fm), set t to the next smaller eigenvalue and compute α = 1 + h / Σ log(λᵢ/t) on the largest h modes. The table reports medians across matrices. β uses six equal-mass bins between the 5th and 35th percentiles.')
    cols=[40,216,276,340,403,470,535]
    for j,row in enumerate([['Matrix family','N','β','80%','50%','20%','10%'],['Shakespeare 128 × 128',240,'0.55','1.34','1.64','2.28','2.93'],['29M K 128 × 384',12,'0.65','1.72','2.11','2.71','2.94'],['29M Q 384 × 384',12,'0.53','1.39','1.80','2.33','2.60'],['I-JEPA 1280 × 1280',128,'0.77','1.17','1.26','1.70','2.10']]):
        line(40,y-13,555,y-13)
        for i,t in enumerate(row):txt(cols[i],y,t,9,ink,'B' if j==0 else 'R','right' if i else 'left')
        y+=23
    y=section(y+10,'Does the MLE cutoff reach into the fitted bulk?',
        'Among the 376 spectra with a converged Slope-MP fit, 86 have MLE cutoff at or below the fitted MP upper edge. In that subset, 44 of 86 MLE exponents fall below 2 (51%). Above the edge, only 40 of 290 do (14%). Slope-MP raises α in 41 of the 86 overlap cases and just 6 of the 290 others. These are descriptive counts. The fitted edge depends on the same spectrum.')
    y=section(y,'What the comparison leaves open',
        'The 29M Q median moves by 1.20 between 80% and 10%. Its rectangular K counterpart moves by 1.23. Shape alone cannot explain the sensitivity. Role, size, training and shared checkpoints confound this comparison. A large β can also reflect weak modes unrelated to an MP bulk.')
    assert y<820,y
    c.showPage()
    head('Paired evidence','Agreement depends on the block','Within-matrix comparisons use exactly the same eigenvalues, with no top-mode trimming.')
    y=section(144,'Modern-29M   /   Block 3 separates two explanations',
        'At step 43,452, L3 K gives MLE 5.84, Slope-MP 5.69 and Silverstein 2.08. The fits retain 15, 19 and 91 modes. The common log errors are 0.113, 0.102 and 0.433 dex. For L3 Q the ranking reverses. Silverstein gives 2.02 and 0.307 dex, edging Slope-MP at 0.317 and improving on MLE at 0.561. A value near 2 has different empirical support even within this block.')
    y=section(y,'Modern-29M   /   Block 5 shows why K and Q need separate plots',
        'For L5 Q the estimates cluster at 1.92, 1.91 and 1.92. For L5 K they split at 1.54, 2.21 and 1.61. The rectangular projection is the more ambiguous case here. Validation PPL rises from 22.4382 at the minimum to 22.5651 at step 45,500. Both pages use seed 42, Full AttnRes AdamW.')
    y=section(y,'Shakespeare   /   Late training changes the comparison',
        'Median SGDM Slope-MP α rises from 1.96 to 2.36 across checkpoints while all five validation perplexities worsen. AdamW moves from 1.92 to 2.02 even as its validation perplexities also worsen. Proximity to 2 alone would favor the later AdamW checkpoint. Validation selected every best state before fitting.')
    y=section(y,'Muon   /   Check numerical stability first',
        'Control L0 Q starts near 2 under both joint fits at the validation minimum. Other blocks can exceed 4. Some Muon fits land at the upper bound of 6.5. The largest Silverstein spread across starts exceeds 5 in control and hold010. Different schedules share seed 1340. Four terminal states have no exact-step validation entry, so their PPL fields stay blank.')
    y=section(y,'I-JEPA   /   Missing fits select a different sample',
        'Of 128 pretrained matrices, 90 fail the relative eigenvalue resolution test. Silverstein returns only 22 estimates on 1K and 14 on 22K. The vision checkpoints have no language-model perplexity. Conclusions from their resolved subset cannot describe all vision layers.')
    assert y<820,y
    c.showPage()
    head('Methods','How to read a matrix page','WeightWatcher 0.9.3   /   16d3856c55c8c35bfc62ef6f1a6ea1343b9ff519   /   CPU float64')
    y=section(138,'Inputs and fits',
        'Split packed attention rows in Q, K, V order. Square the singular values of each projection. Frozen I-JEPA Gram spectra preserve the raw minimum in the CSV and map negative roundoff to zero. WWFit searches cutoffs by its native KS criterion on positive modes. Slope-MP fits an MP plus Pareto mixture. Silverstein starts from Slope-MP and ranks nearby solutions by conditional KS. No fit targets α = 2.')
    y=section(y,'Cutoffs and retained modes',
        'The survival overlay anchors each exponent at the empirical fraction at or above its displayed cutoff. k counts WWFit tail values, Slope-MP posterior selections or Silverstein population fraction converted to rank. For Silverstein the plot uses the empirical rank cutoff. The table compares implied slopes. Native estimator distances are separate CSV fields.')
    y=section(y,'KS, bootstrap p* and log error',
        'Use strict exceedances above t, fit-implied survival (λ/t)¹⁻ᵅ and two-sided KS. The bootstrap draws 999 independent Pareto samples via their uniform probability transform at fixed count, t and α. p* = (1 + draws at least as extreme) / 1000. It does not refit parameters, account for eigenvalue dependence or correct for selection. Treat it as a conditional diagnostic. A second bootstrap refits the Hill exponent for each of 999 draws at the same cutoff. It tests Pareto shape there, without reselecting t. Both tests require two exceedances.')
    y=section(y,'Common window and ERG',
        'RMSE uses base-10 log survival at empirical midranks, in dex. Subscript 10 resets t below the largest ceil(0.1m) values. For new ERG, WeightWatcher sums log[λ / (onset × exp(1/(α−1)))] from largest down to the first negative crossing. Gap = crossing rank − k. Silverstein uses population onset. MLE uses the same formula with xmin as an extension. Missing crossings stay blank.')
    y=section(y,'Reproducibility and limitations',
        'Checkpoint IDs, fit failures, bound flags, initialization diagnostics, original Frobenius gaps and SHA-256 digests accompany the tables. The best and final spectra share training history. Error bars use sample SD across training seeds only. No independent ground-truth α or retained rank is available.')
    assert y<820,y
    c.showPage()

def volume_id(key):
    g,seed,stage,b,role=key
    if g in ('AdamW','SGDM') and seed!='1340':return 2 if g=='AdamW' else 3
    if g.startswith('Muon') and g!='Muon-control':return 4
    if g.startswith('JEPA') and b not in (0,31):return 5 if g=='JEPA-1k' else 6
    return 1
def order(key):
    g,seed,stage,b,role=key
    return (['AdamW','SGDM','Muon','Modern29M','JEPA'].index(g.split('-')[0]),g,seed,stage,b,role)
index=[]
for i,name in enumerate(['KQ-Atlas','AdamW','SGDM','Muon','I-JEPA-1K','I-JEPA-22K'],1):
    volume=f'VOL {i}     /     '+name
    pg=0
    pdf=out/f'{i:02d}-{name}.pdf'
    c=canvas.Canvas(str(pdf),pagesize=(595,842),pageCompression=1,invariant=1)
    c.setTitle(volume+'   |   KQ spectral atlas')
    if i==1:
        intro()
        dashboards()
    for key in sorted(cases,key=order):
        if volume_id(key)!=i:continue
        tag='-'.join(map(str,key))
        c.bookmarkPage(tag)
        c.addOutlineEntry(tag,tag)
        draw(key)
        index.append(dict(zip(keys,key),file=pdf.name,page=pg,plot=tag+'.png'))
    c.save()
    with fitz.open(pdf) as doc:
        assert len(doc)==pg and 30<=pg<=100
        print(pdf,pg,flush=True)
        for r in index:
            if r['file']==pdf.name and not __import__('os').getenv('PDF_ONLY'):
                page=doc[r['page']-1]
                page.get_pixmap(matrix=fitz.Matrix(2,2),clip=fitz.Rect(25,12,570,642)).save(plots/r['plot'])
        if i==1:
            for j in range(4,12):doc[j].get_pixmap(matrix=fitz.Matrix(2,2)).save(plots/f'bars-{j+1}.png')
pd.DataFrame(index).to_csv(out/'index.csv',index=False)
assert len(index)==392
