from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from lookup import OUT
navy='#132F45'; teal='#006D68'; blue='#1262A5'; rust='#B64B1B'; grey='#597385'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ABBEC9','axes.axisbelow':True,'xtick.color':grey,'ytick.color':grey,'pdf.fonttype':42})
def page(title,sub):
 f=plt.figure(figsize=(12,7))
 f.text(.063,.94,'WEIGHTWATCHER  0.9.3     /     ALPHA LOOKUP     •     18 DEC 2026',fontsize=10,color=teal,weight='bold')
 f.text(.063,.858,title,fontsize=21,weight='bold')
 f.text(.063,.80,sub,color=grey,fontsize=12)
 return f
def finish(f,lines):
 for j,line in enumerate(lines): f.text(.064,.14-.036*j,line,fontsize=10,color=navy if j==0 else grey)
 pdf.savefig(f);plt.close(f)
def bars(ax,groups,labels,vals,names):
 y=np.arange(len(groups)); h=.78/len(names)
 for j,(v,name,color) in enumerate(zip(vals,names,[grey,blue,teal,rust])):
  b=ax.barh(y+(j-(len(names)-1)/2)*h,v,h*.85,color=color,label=name)
  ax.bar_label(b,fmt='%.3f',padding=4,fontsize=9)
 ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,np.max(vals)*1.15)
 ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,ncol=len(names),loc='lower left',bbox_to_anchor=(0,1.01),fontsize=10)
 ax.set_xlabel('Mean absolute error in α     •     lower is better')
with PdfPages('Alpha_Lookup_Results.pdf') as pdf:
 d=pd.read_csv(OUT/'artificial.csv')
 f=page('The lookup works best on a regular partial tail','800 fresh matrices  /  25 shapes  /  continuous planted α between 1.5 and 4  /  six entry shuffles each')
 ax=f.add_axes([.245,.26,.686,.45])
 g=['mixed','iid_mixed','dense','iid_dense']
 vals=[[(z[p]-z.target).abs().mean() for z in [d[d.family==k].dropna(subset=['slope']) for k in g]] for p in ['alpha_mle','slope','mixture_pred']]
 bars(ax,g,['20% tail · regular (199)','20% tail · random (199)','Full · regular (200)','Full · random (193)'],vals,['WWFit MLE','Slope MP','20% tail lookup'])
 finish(f,['Each group starts with 200 matrices. Bars use the same rows for all methods and exclude nine failed Slope MP screens.',
 'Regular tails use fixed Pareto quantiles. Random tails draw individual eigenvalues. The remaining modes come from a Gaussian Gram matrix.',
 'The lookup uses the nearest calibrated shape and inverts its median distance curve. It clips out-of-range values to the closest endpoint.'])
 s=pd.read_csv(OUT/'correction_scores.csv')
 f=page('Layer identity explains most of the gain on Shakespeare','Each fold holds out one of five seeds across AdamW and SGDM. The target is fitted Slope MP α.')
 ax=f.add_axes([.24,.265,.69,.44])
 g=[('native','matched'),('native','shakespeare_adamw'),('native','shakespeare_sgdm'),('qkv','matched')]
 vals=[[s[(s.panel==p)&(s.group==k)&(s.method==a)].mae.iloc[0] for p,k in g] for a in ('mixture_pred','trained','depth_median','corrected')]
 labs=[name+' ('+str(s[(s.panel==p)&(s.group==k)].n.iloc[0])+')' for (p,k),name in zip(g,['Native layers','AdamW','SGDM','Separate Q/K/V'])]
 bars(ax,g,labs,vals,['Synthetic lookup','Role + distance','Same layer median','Median + distance'])
 finish(f,['The role lookup uses the three closest distances within one optimizer and layer type. The median uses the exact layer across other seeds.',
 'Of 180 native layers, three failed the fit screen and two lacked enough references. The 120 projection slices reuse the packed weights.',
 'Muon has one seed. Its 28 usable fits out of 72 enter the uncalibrated test only in this comparison. No trained layer has known true α.'])
 f=page('A fixed α can produce very different distances','The full grid contains 16,044 synthetic matrices across 101 shapes. Each curve fixes one construction.')
 v=pd.read_csv(OUT/'forward.csv')
 for i,(name,query) in enumerate([('Change the aspect ratio at M = 128','m==128'),('Change the size for square matrices','q==1')]):
  ax=f.add_axes([.09+i*.46,.26,.38,.43])
  for fam,col,lab in [('pareto',blue,'Dense'),('mixture',teal,'20% tail'),('localized',rust,'Diagonal')]:
   t=v.query(query).query('family==@fam and target==2')
   ax.plot(t.q if i==0 else t.m,t.distance,'o-',label=lab,color=col,ms=4)
  if i: ax.set_xscale('log')
  ax.set_xlabel('Aspect ratio Q = N/M' if i==0 else 'Short dimension M, log scale')
  ax.set_ylabel('Median distance');ax.set_ylim(.10,.55);ax.grid(alpha=.17)
  ax.set_title(name,fontsize=12,pad=11);ax.legend(frameon=False,fontsize=9)
 finish(f,['All curves use planted α = 2. For dense square matrices, median distance rises from 0.307 at M = 60 to 0.491 at M = 6,000.',
 'Dense and diagonal matrices have identical eigenvalues. The diagonal control also changes sparsity and the distribution of entries.',
 'The largest cells have one frame and two shuffles. Treat those points as exploratory. The partial-tail grid ends at M = 1,024.'])
