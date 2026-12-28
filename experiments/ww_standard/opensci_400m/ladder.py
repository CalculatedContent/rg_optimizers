"""Compare only observed publisher releases at approximately 300B tokens."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def table(summary,wide,size):
    a=pd.read_csv(summary).set_index('dataset')
    b=pd.read_csv(wide)
    b=b[b.tag.eq('main')].copy()
    assert len(a)==8 and len(b)==16 and not b.duplicated(['estimator','dataset']).any()
    rows=[]
    for e,id_ in [('Slope-MP','slope'),('MLE','mle')]:
        w=b[b.estimator==e].set_index('dataset').loc[a.index]
        assert np.allclose(a.release_ppl,w.ppl,rtol=1e-10)
        assert np.allclose(a[id_+'_native_release'],w.gram_effective_rank,rtol=1e-10)
        r=w[['step','ppl','successful_fits','expected','arithmetic','gram_effective_rank','geometric',
             'k_over_N_arithmetic','k_over_N_geometric','k_over_N_shifted_harmonic','k_shifted_harmonic']].copy()
        for role in ('K','Q','K+Q'):
            r[role]=a[id_+'_'+role+'_release']
            r[role+'_fits']=a[id_+'_'+role+'_n']
        r['size']=size
        r['estimator']=e
        rows.append(r.reset_index())
    return pd.concat(rows,ignore_index=True)

def chart(df,out):
    small='#35649E';big='#A73D14';ink='#122C3F';slate='#405C70';paper='#FDFCF8'
    by=df[df.estimator.eq('Slope-MP')]
    order=by[by['size'].eq('400M')].sort_values('ppl').dataset
    for e,name in [('Slope-MP','Slope_MP'),('MLE','MLE')]:
        f=plt.figure(figsize=(9,12),facecolor=paper)
        def label(x,y,t,s=11,c=ink,weight='normal',ha='left'):
            f.text(x,y,t,size=s,color=c,weight=weight,ha=ha)
        label(.055,.956,'WEIGHTWATCHER   /   OPEN-SCI v0.01',11,slate,'bold')
        label(.942,.956,e,12,ink,'bold','right')
        label(.055,.898,'How does α change with model size?',24,ink,'bold')
        label(.055,.858,'Each row pairs two releases trained on the same corpus for about 300B tokens.',12,slate)
        label(.055,.818,'●   130M',12,small,'bold')
        label(.24,.818,'◆   400M',12,big,'bold')
        label(.94,.818,'Same 16,384 WikiText-2 targets',11,slate,ha='right')
        d=df[df.estimator.eq(e)]
        for i,(field,title) in enumerate([('ppl','Test perplexity'),('k_shifted_harmonic','Whole-model α'),('K','Key α'),('Q','Query α')]):
            x=.206+.46*(i%2);y=.495-.354*(i//2);w=.271;h=.251
            ax=f.add_axes([x,y,w,h],facecolor=paper)
            a,b=[d[d['size'].eq(k)].set_index('dataset').loc[order,field].to_numpy(float) for k in ['130M','400M']]
            yy=np.arange(len(a))[::-1]
            ax.hlines(yy,a,b,lw=2,color='#A1B5C2')
            ax.scatter(a,yy,c=small,s=40,zorder=3)
            ax.scatter(b,yy,c=big,s=38,marker='D',edgecolors=paper,linewidths=.5,zorder=4)
            ax.set_ylim(-.55,7.55)
            ax.set_yticks(yy,order.tolist(),fontsize=10.3)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(length=0,labelcolor=slate,pad=5)
            ax.spines[:].set_visible(False)
            ax.grid(axis='x',color='#D9E2E7',linewidth=.65)
            ax.set_axisbelow(True)
            ax.margins(x=.095)
            if field!='ppl' and ax.get_xlim()[0]<2<ax.get_xlim()[1]:
                ax.axvline(2,linestyle='--',color=ink,lw=1)
            label(x-.145,y+h+.018,title,14,ink,'bold')
        label(.055,.071,'Keys and queries use Gram effective-rank weights. Whole-model α uses the shifted harmonic',10.5,slate)
        label(.055,.052,'mean weighted by tail count. A dashed line marks α = 2 where it falls within the panel.',10.5,slate)
        label(.055,.029,'Lower test perplexity is better. Only successful matrix fits enter the α averages.',10,ink)
        f.savefig(out/('ladder_'+name+'.jpg'),dpi=210,pil_kwargs={'quality':93,'subsampling':0})
        plt.close(f)

def build():
    base=Path('../opensci_ladder/130m/OpenSci_130M_model_alpha.csv')
    prior=Path('../opensci_seven/results/summary.csv')
    assert hashlib.sha256(base.read_bytes()).hexdigest()=='a4ca54fe69830b157bb9646e32b779a1718a5fe7e48c549910a8bda47f25435c'
    assert hashlib.sha256(prior.read_bytes()).hexdigest()=='10c33da80e08c122581f224da1391e50234f9b93edf4f41ee3bb90d93eb4dc82'
    out=Path('results')
    data=pd.concat([table(prior,base,'130M'),table(out/'summary.csv',out/'averages/model_alpha.csv','400M')])
    assert len(data)==32 and data.groupby(['estimator','dataset']).size().eq(2).all()
    data.sort_values(['estimator','dataset','size']).to_csv(out/'ladder_releases.csv',index=False)
    chart(data,out)

if __name__=='__main__':
    build()
