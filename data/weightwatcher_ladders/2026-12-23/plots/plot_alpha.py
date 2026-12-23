"""Run with Python, pandas, numpy and matplotlib. Inputs are the archived final checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

out = Path(__file__).resolve().parent
base = out.parent
end = pd.read_csv(base/'WW_Ladder_Endpoints.csv')
data = pd.concat(pd.read_csv(p) for family in ['datadecide','pythia']
                 for p in sorted((base/family).glob('*.csv.xz')))
data = data[data.is_main]
assert set(data.uid) == set(end.uid) and not data.duplicated(['uid','matrix_id','estimator']).any()
records = []
for row in end.itertuples():
    for est in ['slope_mp','mle']:
        g = data[(data.uid == row.uid) & (data.estimator == est)]
        for label,mask in [('Keys',g.role=='K'),('Queries',g.role=='Q'),
                           ('K + Q',g.role.isin(['K','Q'])),('Whole model',g.kind=='raw')]:
            h = g[mask & g.fit_ok]
            assert len(h) and np.isfinite(h[['alpha','num_pl_spikes','N']]).all().all() and (h.N>0).all()
            if label != 'K + Q':
                role = {'Keys':'K','Queries':'Q','Whole model':'raw'}[label]
                assert np.isclose(h.alpha.mean(),getattr(row,f'{role}_{est}_mean_alpha'))
            records.append([row.family,row.size_label_m,row.uid,row.wikitext_test_ppl,est,
                            label,len(h),int(mask.sum()),np.average(h.alpha,weights=h.num_pl_spikes/h.N)])
df = pd.DataFrame(records,columns=['family','size_M','uid','test_ppl','estimator','scope',
                                  'valid','total','weighted_alpha'])
assert len(df)==80
df.to_csv(out/'alpha_vs_perplexity.csv',index=False)
ref = pd.read_csv(base/'KQ_scaling.csv')
check = df[df.scope=='K + Q'].merge(ref[ref.is_main],on=['uid','estimator'],validate='1:1')
assert len(check)==20 and np.allclose(check.weighted_alpha,check.alpha_k_over_N)
navy,gray = '#142f49','#48637a'
for est,title in [('slope_mp','Slope-MP'),('mle','WWFit / MLE')]:
    fig,axes=plt.subplots(4,2,figsize=(11,12))
    fig.subplots_adjust(left=.092,right=.975,bottom=.105,top=.815,hspace=.53,wspace=.22)
    fig.text(.035,.95,title+'   /   Mean α vs. test perplexity',weight='bold',fontsize=23,color=navy)
    fig.text(.035,.912,'Final checkpoints  •  Matrix weights = k/N  •  Lower perplexity is farther left',fontsize=15,color=gray)
    for j,(fam,name,col) in enumerate([('datadecide','AI2 DataDecide','#006f70'),('pythia','EleutherAI Pythia','#5c47aa')]):
        fig.text(.092+.485*j,.866,name,fontsize=19,color=col,weight='bold')
        for i,scope in enumerate(df.scope.unique()):
            ax=axes[i,j]
            group=df[(df.estimator==est)&(df.scope==scope)]
            g=group[group.family==fam].sort_values('test_ppl')
            x,y=g.test_ppl,g.weighted_alpha
            lo,hi=group.weighted_alpha.min(),group.weighted_alpha.max()
            if est=='slope_mp' and i<3:
                lo,hi=1.80,2.72
            pad=(hi-lo)*.27
            ax.set_xscale('log')
            ax.set(xlim=(14,175),ylim=(lo-pad,hi+pad))
            ax.set_xticks([15,20,30,50,80,120,160],['15','20','30','50','80','120','160'])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(colors=gray,length=0,pad=5,labelsize=11)
            ax.grid(axis='y',color='#dce5eb')
            if lo-pad<2<hi+pad:
                ax.axhline(2,color='#8397a6',lw=1.5,ls='--')
            ax.plot(x,y,'o-',lw=2.4,ms=8,color=col,markeredgecolor='white')
            for idx,(xx,yy,m) in enumerate(zip(x,y,g.size_M)):
                up=idx%2==0
                if est=="mle" and j==0 and i in (1,2): up=idx in (1,3)
                ax.annotate(str(m)+'M',(xx,yy),xytext=(0,9 if up else -9),textcoords='offset points',
                            va='bottom' if up else 'top',ha='center',color=col,fontsize=11,weight='bold',
                            bbox=dict(facecolor='white',alpha=.84,edgecolor='none',pad=.2))
            ax.set_title(scope,loc='left',fontsize=15,color=navy,weight='bold',pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.text(.53,.048,'WikiText-2 test perplexity  (log scale)',fontsize=15,color=navy,ha='center')
    fig.text(.53,.015,'Labels give nominal model sizes. Each row uses the same vertical scale across families.',ha='center',color=gray,fontsize=12)
    fig.savefig(out/f'{est}.png',dpi=156)
    plt.close(fig)
