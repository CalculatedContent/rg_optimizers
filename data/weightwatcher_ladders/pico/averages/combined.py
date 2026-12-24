import pandas as pd,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator, FuncFormatter
from matplotlib.lines import Line2D
folder=Path(__file__).resolve().parent
x=pd.read_csv(folder/'layer_weights.csv.gz')
keys=['size','step','revision','primary','paloma','estimator']
assert len(x)==18336 and not x.duplicated(keys+['role','block']).any()
assert x.groupby(keys).size().eq(24).all() and x.groupby(keys).N.nunique().eq(1).all()
x['w']=(x.k/x.N).where(x.fit_ok)
x['wa']=x.w*x.alpha_valid
x['kw']=x.w.where(x.role=='K',0)
x['nK']=x.fit_ok & (x.role=='K')
x['nQ']=x.fit_ok & (x.role=='Q')
d=x.groupby(keys,as_index=False).agg(nK=('nK','sum'),nQ=('nQ','sum'),weight=('w','sum'),kw=('kw','sum'),wa=('wa','sum'))
d['alpha']=d.wa/d.weight
d['K_share']=d.kw/d.weight
d['distance']=(d.alpha-2).abs()
assert len(d)==764 and d.alpha.isna().sum()==1
for _,g in x.groupby(keys):
    v=g[g.fit_ok]
    if len(v):assert np.isclose(np.average(v.alpha_valid,weights=v.k),v.wa.sum()/v.w.sum())
d.to_csv(folder/'Pico_KQ_tail.csv',index=False)
p=d[d.primary & (d.step>0)]
assert len(p)==752 and p.alpha.notna().all()
rows=[]
for (s,e),g in p.groupby(['size','estimator']):
 b=g.loc[g.paloma.idxmin()]
 for name,z in [('trained',g),('all24',g[g.nK+g.nQ==24]),('10k+',g[g.step>=10000]),('last25',g.tail(25))]:
    rows.append(dict(size=s,estimator=e,scope=name,n=len(z),rho=z.paloma.corr(z.distance,method='spearman'),rho_alpha=z.paloma.corr(z.alpha,method='spearman'),best_step=b.step,best_ppl=b.paloma,best_alpha=b.alpha,best_K_share=b.K_share,minimum=z.alpha.min(),median=z.alpha.median(),maximum=z.alpha.max(),step10k=g.loc[g.step==10000,'alpha'].iloc[0]))
stats=pd.DataFrame(rows)
stats.to_csv(folder/'Pico_KQ_stats.csv',index=False)
print(stats[stats.scope.isin(['trained','last25'])].round(4).to_string(index=False))
print(p.groupby('size').paloma.quantile([.85,.90]))
colors={'mle':'#c24b19','slope_mp':'#006cb4'}
fig,ax=plt.subplots(3,2,figsize=(12,11))
fig.subplots_adjust(left=.088,right=.965,top=.84,bottom=.095,hspace=.42,wspace=.19)
fig.text(.04,.948,'Pico   /   Keys and queries combined',fontsize=21,weight='bold',color='#122e46')
fig.text(.04,.907,'Tail-weighted mean α across 12 blocks    •    Lower perplexity is to the left',fontsize=12,color='#3d5870')
fig.legend(handles=[Line2D([],[],marker='o',color=c,ls='',ms=8,label=l) for c,l in zip(colors.values(),['MLE','Slope-MP'])],frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(.98,.971),fontsize=12)
for i,(size,title) in enumerate([('tiny','Tiny  ·  11M'),('small','Small  ·  65M'),('medium','Medium  ·  181M')]):
 for j in range(2):
    a=ax[i,j]
    a.set_title(title+'     /     '+('All trained steps' if not j else '100 lowest perplexities'),fontsize=12,weight='bold',loc='left',color='#162e47',pad=9)
    a.axhline(2,ls='--',color='#475767',lw=1.25,zorder=0)
    for e,c in colors.items():
        z=p[(p['size']==size)&(p.estimator==e)].sort_values('paloma')
        if j:z=z.head(100)
        for ok,h in z.groupby((z.nK+z.nQ)==24):
            a.scatter(h.paloma,h.alpha,facecolors=c if ok else 'none',edgecolors='none' if ok else c,alpha=.69 if ok else 1,s=21 if ok else 34,lw=1)
        b=z.iloc[0]
        a.scatter(b.paloma,b.alpha,marker='D',s=75,facecolor=c,edgecolor='white',lw=1,zorder=5)
    if not j:
        a.set_xscale('log')
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_locator(FixedLocator([[150,300,600,1200,2000],[50,100,200,400,800],[30,80,200,500,1200]][i]))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
        a.set_ylabel('Mean α',fontsize=11)
    else:
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.set_ylim(1.82,[2.25,2.62,2.96][i])
    a.yaxis.set_major_locator(MaxNLocator(6))
    a.grid(alpha=.14)
    a.margins(x=.06,y=.08)
    a.spines[['right','top']].set_visible(False)
    a.spines[['left','bottom']].set_color('#c1ccd6')
    a.tick_params(colors='#344f64',labelsize=10)
    if i==2:a.set_xlabel('Paloma perplexity  ·  '+('linear scale' if j else 'log scale'),labelpad=7)
fig.text(.048,.024,'Dashed line at α = 2. Diamonds mark minimum perplexity. Open circles indicate fewer than 24 valid fits.',fontsize=11,color='#3d5870')
fig.savefig(folder/'Pico_KQ_tail.png',dpi=170)
