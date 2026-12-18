"""Draw the one-start K1 comparison from a saved muon.csv."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter,FixedLocator,FuncFormatter
from bank import ss
from search import ks
here=Path('dyadic/optimizers')
src=Path(sys.argv[1]) if len(sys.argv)>1 else here/'pilot'/'muon.csv'
x=np.array(json.loads(Path('dyadic/atlas.json').read_text())['K1'])
n=len(x)
with src.open() as f:
    q={r['solver']:r for r in csv.DictReader(f) if r['label']=='K1' and r['method']=='drop2'}
assert len(q)==3
for field in ['p_alpha','p_mass','p_logscale','p_logonset']:
    assert len({r[field] for r in q.values()})==1
fig,axes=plt.subplots(1,2,figsize=(12,6))
fig.subplots_adjust(left=.082,right=.96,bottom=.27,top=.745,wspace=.25)
navy='#132D44'
fig.text(.05,.91,'Muon K1  |  The same start gives three different exponents',fontsize=19,weight='bold',color=navy)
fig.text(.05,.845,'Shakespeare final checkpoint    •    128 × 128    •    Four-window grid start at α = 1.90, mass = 1/128',fontsize=12,color='#36546E')
a,b=axes
for ax in axes:
    ax.grid(True,which='major',color='#DFE9F1',lw=.8,zorder=-2)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#C1CFDA')
    ax.tick_params(colors=navy,labelsize=10)
    ax.set_axisbelow(True)
    ax.set_xlabel('Sample eigenvalue λ',fontsize=11,color=navy)
a.set_title('Full cumulative distribution',loc='left',fontsize=13,weight='bold',color=navy,pad=9)
b.set_title('Upper ranks and model extrapolation',loc='left',fontsize=13,weight='bold',color=navy,pad=9)
a.set(xscale='log',xlim=(x.min()*.9,x.max()*1.1),ylim=(-.03,1.03),ylabel='Fraction below λ')
b.set(xscale='log',yscale='log',xlim=(7,130),ylim=(.3,66),ylabel='Expected count above λ')
b.axvspan(x[-1],130,color='#F1F4F7',zorder=-1)
b.text(60,25,'Beyond largest\nobserved λ',ha='center',fontsize=9,color='#587189')
b.xaxis.set_major_locator(FixedLocator([8,12,20,32,50,80,120]))
b.yaxis.set_major_locator(FixedLocator([.5,1,2,4,8,16,32,64]))
for axis in [b.xaxis,b.yaxis]:
    axis.set_major_formatter(FuncFormatter(lambda z,_:f'{z:g}'))
    axis.set_minor_formatter(NullFormatter())
a.scatter(x,(np.arange(n)+.5)/n,s=8,c=navy,label='Data',zorder=4)
b.scatter(x,np.arange(n)[::-1]+.5,s=14,c=navy,zorder=4)
for i,(solver,label,color,style) in enumerate([('trf','TRF','#0269A0','-'),('dogbox','Dogbox','#C45117','--'),('lbfgsb','L-BFGS-B','#087862',':')]):
    r=q[solver]
    alpha,scale,f,ratio,rank,onset,k=[float(r[key]) for key in ['alpha','scale','fraction','ratio','rank','onset','KS']]
    t=np.r_[1.,ratio*np.exp(ss._LOG_QUANTILES/(alpha-1))]
    w=np.r_[1.-f,f*ss._MASSES]
    z,F,ok=ss._forward(t,w,1.,np,refine_bulk=True,bulk_points=2048)
    assert ok and abs(ks(np.interp(x/scale,z,F,left=0.,right=1.))-k)<1e-8
    u=np.geomspace(x[0]/2,130.,4096)
    y=np.interp(u/scale,z,F,left=0.,right=1.)
    a.plot(u,y,style,color=color,lw=2.7,label=label)
    b.plot(u,n*(1-y),style,color=color,lw=2.7)
    l=.086+i*.300
    fig.text(l,.139,f'{label}     α = {alpha:.3f}     k = {int(rank)}',color=color,fontsize=12,weight='bold')
    fig.text(l,.099,f'KS {k:.5f}     Population onset {onset:.2f}',fontsize=10,color=navy)
a.legend(loc='upper left',frameon=False,fontsize=10)
fig.text(.05,.033,'Points use empirical midranks. Lines use the same Silverstein CDF at higher quadrature resolution. The shaded range has no observations.',fontsize=10,color='#425E77')
fig.savefig(here/'muon_k1.png',dpi=150)
