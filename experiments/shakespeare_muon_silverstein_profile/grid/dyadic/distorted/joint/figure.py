"""Summary of paired cutoff recovery and sensitivity to storing the initial scale."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
HERE=Path(__file__).resolve().parent
ink='#172d41'
muted='#48657c'
orange='#b34d22'
teal='#006f71'
blue='#385697'
shade='#e2e9ef'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
    'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':shade,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0})
d=pd.read_csv(HERE/'paired.csv')
p=d.query("stage=='refined' and metric=='hit' and reference=='AD'")
t=pd.read_csv(HERE/'tolerance.csv')
t=t.query("stage=='refined' and reference=='AD' and method=='joint' and width=='128'")
s=pd.read_csv(HERE/'serialization_detail.csv.gz')
s=s[s.both & (s.scenario!='MP')]
assert len(p)==8 and len(t)==7 and len(s)==190
fig=plt.figure(figsize=(12,7),facecolor='white')
fig.text(.075,.935,'Where does Joint AD improve cutoff recovery?',fontsize=19,weight='bold')
fig.text(.075,.894,'Silverstein single starts on matched 128 × N simulations   •   16 independent seeds, four positive scenarios per shape',fontsize=11,color=muted)
a=fig.add_axes([.09,.545,.52,.248]); b=fig.add_axes([.715,.545,.249,.248])
c=fig.add_axes([.09,.142,.39,.236]); g=fig.add_axes([.586,.142,.378,.236])
for ax in [a,b,c,g]:ax.set_axisbelow(True)
fig.text(.075,.827,'A   Hit rate relative to full AD, in percentage points',fontsize=12,weight='bold')
fig.text(.665,.827,'B   Joint vs full AD, paired outcomes',fontsize=12,weight='bold')
fig.text(.075,.416,'C   Square fits at different error tolerances',fontsize=12,weight='bold')
fig.text(.547,.416,'D   Effect of rounding the initial scale',fontsize=12,weight='bold')
widths=['128','160','384','all'];labels=['Q = 1','Q = 1.25','Q = 3','Pooled']
y=np.array([3,2,1,0])
a.axvline(0,color=muted,lw=1)
for method,label,color,delta in [('joint','10/20/30%',teal,.14),('drop2','Four windows',blue,-.14)]:
    m=p[p.method==method].set_index('width').loc[widths]
    a.errorbar(m.delta,y+delta,xerr=[m.delta-m.low,m.high-m.delta],ls='',fmt='o',capsize=3,
               color=color,ms=5,lw=1.6,label=label)
a.set(xlim=(-50,40),xticks=np.arange(-50,41,10),ylim=(-.55,3.55),yticks=y,yticklabels=labels)
a.grid(axis='x',color=shade)
a.legend(loc='lower left',ncol=2,frameon=False,bbox_to_anchor=(0,-.42),fontsize=9.5)
m=p[p.method=='joint'].set_index('width').loc[widths]
left=np.zeros(len(m))
for key,label,color,text in [('larger','Gained',teal,'white'),('ties','Tied',shade,ink),('smaller','Lost',orange,'white')]:
    width=m[key].to_numpy()/m.pairs.to_numpy()
    b.barh(y,width,left=left,height=.62,color=color,label=label)
    for slot,start,size,count in zip(y,left,width,m[key]):
        if size<.05:
            b.text(start+size+.02,slot,str(count),color=color,weight='bold',ha='left',va='center',fontsize=9)
        else:
            b.text(start+size/2,slot,str(count),color=text,ha='center',va='center',weight='bold',fontsize=9)
    left+=width
b.set(yticks=y,yticklabels=labels,xlim=(-.03,1.07),xticks=[],ylim=(-.55,3.55))
b.spines['bottom'].set_visible(False)
b.legend(ncol=3,loc='lower left',bbox_to_anchor=(-.15,-.42),frameon=False,fontsize=9,handlelength=1.1,columnspacing=1.1)
for key,label,color in [('hits','10/20/30%',teal),('ref_hits','Full AD',muted)]:
    c.plot(t.tolerance,100*t[key]/64,marker='o',ms=4.5,lw=2,color=color,label=label)
c.set(xticks=t.tolerance,yticks=[0,25,50,75,100],ylim=(0,100),xlabel='Allowed relative onset error',ylabel='Hit rate')
c.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
c.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
c.legend(loc='upper left',frameon=False,fontsize=9)
c.grid(axis='y',color=shade)
values=[s[s.width==n].alpha_abs for n in (128,160,384)]
rng=np.random.default_rng(18)
for i,x in enumerate(values):
    g.scatter(i+rng.uniform(-.18,.18,len(x)),np.maximum(x,1.e-7),s=15,alpha=.8,edgecolor='none',color=np.where(x>=1,orange,teal))
g.set_yscale('log')
g.axhline(1,lw=1,ls='--',color=orange)
g.set(yticks=[1.e-7,1.e-5,1.e-3,1.e-1,1],xlim=(-.5,2.5),xticks=[0,1,2],xticklabels=['Q = 1','Q = 1.25','Q = 3'],ylim=(4.e-8,10),ylabel='Absolute change in α')
g.set_yticklabels(['≤10⁻⁷','10⁻⁵','10⁻³','0.1','1'])
g.grid(axis='y',color=shade)
fig.text(.075,.037,'A–B   Hits require onset within 25% of truth. Panel A shows paired 95% seed-bootstrap intervals.    D   190 pairs accepted at both precisions.',fontsize=9.3,color=muted)
fig.savefig(HERE/'matched.png',dpi=150)
