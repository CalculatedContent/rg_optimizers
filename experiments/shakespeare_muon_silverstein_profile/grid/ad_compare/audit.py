"""Run after mp_ad, mle and controls. Generate paired whole-matrix intervals and comparison figure."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from mp_ad import AD,ad_residual
df=pd.read_csv('controls.csv')
mle=pd.read_csv('mle.csv')
mp=pd.read_csv('mp.csv')
assert len(df)==672 and len(mp)==56 and len(mle)==160
assert df.converged.all()
rng=np.random.default_rng(930412)
for j in range(50):
    p=np.sort(rng.uniform(size=128)); u=(np.arange(128)+.5)/128
    res=ad_residual(p,u)
    penalty=np.sum(.25*(np.sqrt(1+4*res**2)-1))
    np.testing.assert_allclose(penalty,2*len(p)*(AD(p)-AD(u)),atol=1e-10)
pairs=[('mle_native_ks','mle_ad'),('mle_native_ks','mle_ad_per_h'),('mle_strict_ks','mle_ad'),
       ('slope','AD_slope'),('slope','AD_only')]
ix=np.hstack([rng.integers(i,i+32,size=(10000,32)) for i in [0,32,64]])
rows=[]
for score in ['onset_pct','alpha_error','hit']:
    d=df.pivot(index=['design','seed'],columns='method',values=score).sort_index()
    assert d.shape==(96,7) and not d.isna().any().any()
    for base,alt in pairs:
        delta=(d[alt]-d[base]).values
        low,high=np.quantile(delta[ix].mean(axis=1),[.025,.975])
        rows.append(dict(score=score,base=base,alt=alt,base_mean=d[base].mean(),alt_mean=d[alt].mean(),
                         change=delta.mean(),low=low,high=high))
pd.DataFrame(rows).to_csv('paired.csv',index=False)
b=mle.query("domain=='all' and h_min==10")
labels=['WWFit KS','WWFit AD','WWFit AD / h','Slope MP','Slope MP + AD','MP + Pareto, AD only']
colors=['#215d8c','#ad4629','#00826d','#215d8c','#ad4629','#00826d']
keys=['mle_native_ks','mle_ad','mle_ad_per_h','slope','AD_slope','AD_only']
sel=[b[b.criterion==k[4:]] if k.startswith('mle_') else mp[mp.method==k] for k in keys]
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'font.family':'DejaVu Sans','axes.edgecolor':'#93a4ab','text.color':'#192f42'})
fig,(a,c)=plt.subplots(1,2,figsize=(11,5.55))
fig.subplots_adjust(left=.18,bottom=.22,top=.77,right=.95,wspace=.20)
fig.text(.04,.91,'Does Anderson–Darling find a better cutoff?',weight='bold',fontsize=18)
fig.text(.04,.85,'Left  |  Known onsets in 96 simulated spectra.     Right  |  Same selectors on the final Shakespeare Muon L1 K matrix.',fontsize=10)
ys=[5.5,4.5,3.5,2,1,0]
for i,k in enumerate(keys):
    mean=df[df.method==k].onset_pct.mean()
    t=sel[i][sel[i].matrix=='K1'].iloc[0]
    cut=t.cutoff if i<3 else t.onset
    a.barh(ys[i],mean,color=colors[i],height=.6)
    a.text(mean+1,ys[i],f'{mean:.1f}%',va='center')
    c.barh(ys[i],cut,color=colors[i],height=.6)
    c.text(cut+.35,ys[i],f'{cut:.2f}' if cut>.001 else f'{cut:.6f}',va='center')
a.set_yticks(ys,labels);c.set_yticks([])
a.set(xlim=(0,83),xlabel='Mean absolute percentage error')
c.set(xlim=(0,28),xlabel='Cutoff in eigenvalue units')
for ax in (a,c):
    ax.grid(axis='x',alpha=.25)
    ax.set_axisbelow(True)
a.set_title('Cutoff error in simulations',loc='left',weight='bold',pad=10)
c.set_title('Selected cutoff on L1 K',loc='left',weight='bold',pad=10)
fig.text(.04,.052,'WWFit tests observed cutoffs with at least 10 strict exceedances (h). MP mixtures allow overlap and use two starts.\nThe L1 K cutoff has no known ground truth. Its Slope MP + AD estimate drops to 0.000129 with 11 starts.',fontsize=10)
fig.savefig('comparison.png',dpi=160)
