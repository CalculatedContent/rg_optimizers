"""Render all panels directly from exported tables. Run at study root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MultipleLocator,NullLocator
from scipy.integrate import cumulative_trapezoid
from scipy.special import betainc
from matplotlib import font_manager as fm
out=Path('figures')
out.mkdir(exist_ok=True)
font=Path('/usr/share/fonts/truetype/artifacts/inter')
if font.exists():
    for f in font.glob('*.ttf'): fm.fontManager.addfont(str(f))
dark='#152E46'; gray='#50657A'; teal='#007A70'; blue='#4163BD'; orange='#D67619'; red='#BE3F64'; gold='#F9EDD7'; lav='#8262AE'
plt.rcParams.update({'font.family':'Inter' if font.exists() else 'DejaVu Sans','font.size':11,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#9AAEBD','axes.axisbelow':True,'axes.grid':True,'grid.color':'#E2EAF0','grid.linewidth':.7,'axes.labelcolor':dark,'axes.titlecolor':dark,'text.color':dark,'axes.titlesize':12,'axes.titleweight':'bold','axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'xtick.color':gray,'ytick.color':gray,'lines.linewidth':2,'legend.frameon':False,'mathtext.fontset':'dejavusans','xtick.minor.visible':False,'ytick.minor.visible':False})
def data(s):return pd.read_csv('tables/'+s+'.csv')
def make(title,deck):
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.75))
    fig.subplots_adjust(left=.073,right=.977,top=.72,bottom=.16,wspace=.26)
    fig.text(.023,.914,title,fontsize=16.5,weight='bold')
    fig.text(.023,.846,deck,fontsize=11,color=gray)
    return fig,a,b
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=185,facecolor='white')
    plt.close(fig)



tags=['sgdm','long','adamw']
labels=['SGDM 20k','SGDM 100k','AdamW 20k']
s=pd.read_csv('storage.csv')
ops=pd.read_csv('product.csv')
m=pd.read_csv('metrics.csv')
r=pd.read_csv('ranks.csv')
d=pd.read_csv('holdout.csv.gz')
fig,a,b=make('Compressing the score operator best preserves predictions',
    'Equal storage for all methods. Each point is one checkpoint. The line connects the mean for each training condition.')
def curves(ax,table,methods,names,ys,log=True):
    for i,(method,lab,color) in enumerate(zip(methods,names,[blue,orange,teal])):
        vals=np.array([table.query('tag==@tag and method==@method')[ys] for tag in tags])
        x=np.arange(3)+(i-1)*.11
        ax.plot(x,vals.mean(1),c=color,lw=1.5,alpha=.9,label=lab,marker='D',ms=5)
        for j,y in enumerate(vals):ax.scatter(x[j]+np.linspace(-.04,.04,len(y)),y,fc=color,ec='white',lw=.4,s=22,alpha=.79)
    ax.set_xticks(np.arange(3),labels);ax.set_xlim(-.38,2.38)
    if log:ax.set_yscale('log')
    ax.grid(False,axis='x')
curves(a,s,['uniform','energy','product'],['Equal rank','Weight energy','Head product'],'kl')
curves(b,s,['uniform','energy','product'],['Equal rank','Weight energy','Head product'],'changed')
a.set_title('A    /    Predictive KL, nats per target',loc='left',pad=8)
b.set_title('B    /    Changed top-1 decisions',loc='left',pad=8)
fig.legend(*a.get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.014),fontsize=10.3)
save(fig,'compression')
fig,a,b=make('The best rank allocation depends on the training run',
    'Every method uses the same total Q and K rank within a checkpoint. Lower predictive divergence is better.')
t=m[m.group=='matched']
curves(a,t,['ww','half','energy'],['WW ranks','Half-step ranks','Weight energy'],'kl')
curves(b,t,['ww','half','energy'],['WW ranks','Half-step ranks','Weight energy'],'changed')
a.set_title('A    /    Predictive KL, nats per target',loc='left',pad=8)
b.set_title('B    /    Changed top-1 decisions',loc='left',pad=8)
fig.legend(*a.get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.014),fontsize=10.3)
save(fig,'matched')
fig,a,b=make('Rank gaps tend to be smaller near an exponent of two',
    'Dots show individual projections, short bars show medians. Each group includes five checkpoints and 120 projections.')
for i,tag in enumerate(tags):
    u=r[r.tag==tag]
    for j,near in enumerate([False,True]):
        v=u[u.near==near];y=(v.ww-v.erg).abs()
        x=i+(j-.5)*.34
        a.scatter(x+np.random.default_rng(i+j*8).uniform(-.112,.112,len(y)),y,s=14,alpha=.52,ec='none',fc=teal if near else blue)
        a.plot([x-.13,x+.13],[np.median(y)]*2,c=dark,lw=2.6)
    counts=[((u.near)&(u.role==k)).sum() for k in ('K','Q','V','O','in','out')]
    for j,val in enumerate(counts):
        if val:
            b.bar(i,val,bottom=sum(counts[:j]),color=[teal,blue,orange,red,lav,gray][j],width=.56)
            b.text(i,sum(counts[:j])+.5*val,('K','Q','V','O','MLP in','MLP out')[j]+'  '+str(val),ha='center',va='center',fontsize=9,color='white',weight='bold')
a.set_xticks(range(3),labels);b.set_xticks(range(3),labels);b.set_ylim(0,45);b.set_xlim(-.55,2.55)
a.set_title('A    /    Absolute WW to ERG rank gap',loc='left',pad=8)
b.set_title('B    /    Which layers fall in the band?',loc='left',pad=8)
a.set_ylim(-3,91)
a.legend(handles=[Line2D([0],[0],marker='o',ls='',c=c,label=n) for c,n in [(blue,'Outside'),(teal,'1.90 to 2.10')]],loc='upper left',ncol=2,fontsize=9.5)
for ax in (a,b):ax.grid(False,axis='x')
save(fig,'gap')
fig,a,b=make('The lower-bulk estimate needs an option to abstain',
    '1,600 fresh draws. Left, only the 183 sharp cases that passed the screen. Right, all 400 draws in each family.')
q=d[(d.family=='sharp')&(d.status=='sharp-candidate')]
for col,l,c in [('kww','WW cutoff',blue),('rank','Three MP models',teal)]:
    err=(q[col]-q.k).abs().sort_values()
    a.step(err,np.arange(1,len(q)+1)/len(q),where='post',color=c,label=l)
a.set_xscale('symlog',linthresh=2);a.set_xticks([0,1,2,5,10,30,100,200],list(map(str,[0,1,2,5,10,30,100,200])))
a.legend(loc='lower right',fontsize=10);a.set_xlabel('Absolute error in estimated rank');a.yaxis.set_major_formatter(PercentFormatter(1))
a.set_title('A    /    Fraction within a given error',loc='left',pad=8)
for j,f in enumerate(['sharp','smooth','lognormal','white']):
    z=d[d.family==f]
    num=(z.status=='sharp-candidate').sum()
    b.barh(j,num/4,color=teal if j==0 else orange,height=.5)
    b.text(num/4+.8,j,f'{num} / 400',va='center',fontsize=10)
b.set_yticks(range(4),['Sharp','Smooth','Lognormal','White']);b.set_xlim(0,58);b.invert_yaxis();b.xaxis.set_major_formatter(PercentFormatter(100))
b.set_xlabel('Share assigned a sharp cutoff');b.set_title('B    /    How often the screen accepts',loc='left',pad=8)
save(fig,'holdout')

