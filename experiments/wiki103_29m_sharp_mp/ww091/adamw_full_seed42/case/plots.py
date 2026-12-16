from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FormatStrFormatter
P=Path(__file__).resolve().parent
O=Path(sys.argv[1]) if len(sys.argv)>1 else P.parents[1]/'figures'
O.mkdir(exist_ok=True,parents=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.size':14,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':15})
R,B,G,K='#BD3D35','#1262B3','#087550','#202934'
for key,name,out in [(True,'L3_K','casekey'),(False,'L5_MLP_OUT','casedown')]:
 d=pd.read_csv(P/(name+'.csv')); t=pd.read_csv(P/(name+'_cdf.csv'))
 r=pd.read_csv(P/'results.csv'); m,s,h=r[r.matrix==name].itertuples(index=False)
 f=plt.figure(figsize=(10,5.7),layout='constrained')
 grid=f.add_gridspec(2,2,height_ratios=[1.25,1])
 a,b,c=[f.add_subplot(i) for i in (grid[0,:],grid[1,0],grid[1,1])]
 for ax in a,b,c:
    ax.set_xscale('log');ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    ax.tick_params(which='minor',labelbottom=False,labelleft=False)
 for ax in a,b:ax.set_yscale('log')
 centers=np.sqrt(d.left*d.right)
 a.bar(d.left,d.observed,width=d.right-d.left,align='edge',color='#bac3ce',edgecolor='white',label='Measured')
 z=np.geomspace(m.cutoff,t.x.max(),100); y=m.tested/len(t)*(z/m.cutoff)**(1-m.alpha)
 a.plot(z,y*(m.alpha-1)/z,color=R,lw=3,label=f'MLE  {m.alpha:.2f}',zorder=6)
 b.scatter(t.x,1-t.emp,color=K,s=17,zorder=5)
 b.plot(z,y,color=R,lw=3,zorder=4)
 for j,col,lab in [('slope',B,f'Slope MP  {s.alpha:.2f}'),('silver',G,f'Silverstein  {h.alpha:.2f}')]:
    a.plot(centers,d[j].where(d[j]>0),color=col,lw=2.6,label=lab)
    b.plot(t.x,1-t[j],color=col,lw=2.5)
    c.plot(t.x,t[j]-t.emp,color=col,lw=2.2)
 a.set_ylim((.001,10) if key else (.0001,3))
 a.set_ylabel('Density');a.set_title('Block 3 key  •  128 eigenvalues' if key else 'Block 5 MLP down projection  •  384 eigenvalues',loc='left')
 handles,labels=a.get_legend_handles_labels();f.legend([handles[i] for i in [3,0,1,2]],[labels[i] for i in [3,0,1,2]],loc='outside upper center',ncol=4,frameon=False,columnspacing=1.3,handlelength=1.6)
 b.set_title('Upper tail',loc='left');b.set_ylabel('Fraction above')
 b.set_xlim((1,4.4) if key else (2,17));b.set_ylim((.001,.38) if key else (.001,.6))
 b.xaxis.set_major_locator(FixedLocator([1,1.5,2,3,4] if key else [2,3,5,8,12,16]))
 b.xaxis.set_major_formatter(FormatStrFormatter('%g'))
 c.axhline(0,color=K,lw=1,ls='--');c.set_title('Whole spectrum',loc='left');c.set_ylabel('CDF error')
 for ax in b,c:ax.set_xlabel('Eigenvalue')
 f.savefig(O/(out+'.pdf'));plt.close(f)
