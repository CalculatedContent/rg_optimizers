"""Render the trained-panel summary and the Muon K1 sensitivity example."""
from study import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
navy='#17354a';gray='#3c5365'
colors=['#bb522e','#8762a0','#157873','#3473bb']
methods=['pdf','cdf','ccdf','integrated_ccdf']
names=['PDF','CDF','CCDF','Integrated\nCCDF']
def clean(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dce4e8',lw=.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=gray,length=0,pad=6)
def plot_summary():
    t=pd.read_csv(OUT/'summary.csv').set_index(['group','metric'])
    s=pd.read_csv(OUT/'recovery.csv').query("design=='all'").set_index('metric')
    fig,axes=plt.subplots(1,3,figsize=(13.7,5))
    fig.subplots_adjust(left=.055,right=.985,top=.712,bottom=.246,wspace=.25)
    fig.text(.035,.91,'A stable curvature peak can miss the tail onset',weight='bold',fontsize=19,color=navy)
    fig.text(.035,.825,'The first two panels show how often the estimated rank changed by ≤10% of the spectrum across three bandwidths.',fontsize=11,color=gray)
    for ax,title,key in zip(axes,['Trained matrices  ·  1,973','Key and query  ·  524','Known cutoff hit rate  ·  96'],['trained','KQ','additive']):
        y=[t.loc[(key,method),'stable_pct'] if key!='additive' else 100*s.loc[method,'onset_hit']/96 for method in methods]
        bars=ax.bar(range(4),y,width=.68,color=colors)
        ax.bar_label(bars,labels=[f'{v:.1f}%' for v in y],fontsize=10,padding=3,color=navy)
        ax.set_ylim(0,100);ax.set_xticks(range(4),names,fontsize=9)
        ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'],fontsize=9)
        ax.set_title(title,fontsize=12,loc='left',fontweight='bold',pad=10,color=navy)
        clean(ax)
    fig.text(.035,.063,'The right panel uses independent MP + Pareto mixtures. A hit falls within 25% of the known onset at log bandwidth 0.24.',fontsize=10,color=gray)
    fig.savefig(OUT/'stability.png',dpi=150)
    plt.close(fig)
def plot_k1():
    x=np.array(json.loads((ROOT/'atlas.json').read_text())['K1'])
    c=[curves(x,bw) for bw in BANDWIDTHS]
    d=[scan(x,bw) for bw in BANDWIDTHS]
    fig,axes=plt.subplots(1,3,figsize=(13.4,5.35))
    fig.subplots_adjust(left=.06,right=.984,top=.73,bottom=.26,wspace=.245)
    fig.text(.04,.9,'Muon L1 K    /    The CCDF peak follows the search boundary',weight='bold',fontsize=17,color=navy)
    fig.text(.04,.821,'Each dot marks maximum absolute log-curvature. Numbers above the curves give the retained ranks in bandwidth order.',fontsize=10.6,color=gray)
    for ax,method in zip(axes,['pdf','cdf','ccdf']):
        picks=[]
        for j,(g,levels,mask) in enumerate(c):
            conf=d[j][method];y=levels[method]
            ax.plot(np.exp(g),y,color=colors[j],lw=1.,alpha=.24)
            ax.plot(np.exp(g),np.where(mask,y,np.nan),color=colors[j],lw=2.2,label=f'{BANDWIDTHS[j]:.2f}')
            ax.scatter([conf['cutoff']],[np.interp(np.log(conf['cutoff']),g,y)],s=46,edgecolor='white',zorder=5,color=colors[j])
            picks.append(str(conf['rank']))
        ax.set_xscale('log')
        ax.set_ylim(*{'pdf':(-9,2),'cdf':(-6,0.35),'ccdf':(-5.9,.4)}[method])
        ax.set_title('log '+method.upper()+'   ·   ranks '+' / '.join(picks),fontsize=11.4,loc='left',fontweight='bold',color=navy,pad=12)
        ax.set_xlabel('Eigenvalue',fontsize=10,color=gray)
        clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.49,.087),ncol=3,frameon=False,fontsize=10,title='Smoothing bandwidth in log units',title_fontsize=9)
    fig.text(.04,.026,'Faint segments lie outside the admissible search region. All three CCDF peaks occur at the final eligible point.',fontsize=10,color=gray)
    fig.savefig(OUT/'K1.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':plot_summary();plot_k1()
