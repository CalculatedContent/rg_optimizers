"""Main-run and control summaries, within-run moving block checks and pooled fit audit."""
import pandas as pd, numpy as np
from scipy.stats import rankdata
from pathlib import Path
def read(file):return pd.read_csv(file,float_precision='round_trip')
def out(a,f):a.to_csv(f,index=False,float_format='%.12g')
a=read('means_by_run.csv')
u=read('layers_by_run.csv')
p=read('paired_runs.csv')
d=read('by_layer.csv.gz')
w=read('points.csv.gz')
keys=['family','run','estimator','role']
def group(v):
    return v.family.mask(v.run.str.endswith('_lr_ablation'),'Gemstones LR')
for v in (a,u,p,w,d):v['cohort']=group(v)
ck=['cohort','estimator','role']
p=p.merge(u[keys+['frac_near_01','frac_near_02','frac_near_03','consistent','near_best','best_distance','best_alpha']],on=keys,validate='1:1')
t=p.groupby(ck)
lay=t.median(numeric_only=True)
lay['runs']=t.run.nunique()
out(lay.reset_index(),'KQ_layers.csv')
a['positive']=a.rho>0
a['closer']=a.rho_distance>0
t=a.groupby(ck+['method'])
af=t.median(numeric_only=True)
af['runs']=t.run.nunique()
af['positive']=t.positive.sum()
af['closer']=t.closer.sum()
af['p25']=t.rho_distance.quantile(.25);af['p75']=t.rho_distance.quantile(.75)
af=af.reset_index()
out(af,'KQ_averages.csv')
bal=[]
for scope,exc in [('Main',['Gemstones LR']),('Without AI2',['Gemstones LR','DataDecide'])]:
    temp=af[~af.cohort.isin(exc)].copy()
    q=temp.groupby(['estimator','role','method'])
    bb=q[['rho','rho_distance','tau','tau_distance','dist_late','near_fraction','best_alpha']].median()
    bb['families']=q.cohort.size()
    bb['positive_families']=q.rho_distance.apply(lambda x:(x>0).sum())
    bb['worst']=q.rho_distance.min()
    bb['best']=q.rho_distance.max()
    bb['scope']=scope
    v=[]
    for f in temp.cohort.unique():
        v.append(temp[temp.cohort!=f].groupby(['estimator','role','method']).rho_distance.median())
    bb['drop_one_low']=pd.concat(v,axis=1).min(axis=1)
    bb['drop_one_high']=pd.concat(v,axis=1).max(axis=1)
    bal.append(bb.reset_index())
out(pd.concat(bal),'KQ_robustness.csv')
# Each tail-pooled checkpoint: quantify the cost of averaging signed offsets before taking absolute values.
g=d[d.valid.eq(1)].copy()
g['t']=g.k/g.N;g['tK']=g.t*g.role.eq('K')
g['tA']=g.t*g.alpha;g['tD']=g.t*abs(g.alpha-2)
g['near']=abs(g.alpha-2)<=.2
g['below']=g.alpha<2
gp=g.groupby(['cohort','run','estimator','ppl','step'])
h=gp[['t','tA','tD','tK']].sum().div(gp.t.sum(),axis=0).drop(columns='t')
h['layer_near']=gp.near.mean();h['layer_below']=gp.below.mean()
h=h.reset_index().rename(columns={'tA':'mean_alpha','tD':'mean_abs','tK':'key_share'})
h['abs_mean']=abs(h.mean_alpha-2)
h['cancellation']=h.mean_abs-h.abs_mean
assert h.cancellation.min()>-1.e-10
out(h,'pooled_checkpoints.csv')
z=w[(w.role=='KQ')&(w.method=='Tail k/N')].dropna(subset='alpha')
assert len(h)==len(z)
np.testing.assert_allclose(z.merge(h,on=['run','step','estimator'],validate='1:1').mean_alpha,z.alpha,atol=1e-7)
bs=[]
rng=np.random.default_rng(8320)
def cor(x,y):
    a=rankdata(x,axis=-1);b=rankdata(y,axis=-1)
    a-=a.mean(axis=-1,keepdims=True);b-=b.mean(axis=-1,keepdims=True)
    return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
for (family,r,e),j in h.groupby(['cohort','run','estimator']):
    j=j.sort_values('step')
    n=len(j);b=j.loc[j.ppl.idxmin()]
    row=dict(cohort=family,run=r,estimator=e,n=n,best_ppl=b.ppl,best_step=b.step,best_alpha=b.mean_alpha,best_abs_mean=b.abs_mean,best_mean_abs=b.mean_abs,best_near=b.layer_near,best_below=b.layer_below,best_K_share=b.key_share,median_K_share=j.key_share.median())
    if n>=30:
        L=round(np.sqrt(n))
        row['block_length']=L
        ix=rng.integers(n-L+1,size=(1024,int(np.ceil(n/L))))
        idx=(ix[:,:,None]+np.arange(L)[None,None,:]).reshape(1024,-1)[:,:n]
    for field in ['mean_alpha','abs_mean','mean_abs']:
        x,y=j.ppl.values,j[field].values
        row[field+'_rho']=cor(x,y)
        if n>=30:
            rho=cor(x[idx],y[idx])
            row[field+'_low'],row[field+'_high']=np.nanquantile(rho,[.025,.975])
    bs.append(row)
bs=pd.DataFrame(bs)
out(bs,'KQ_tail.csv')
a2=a[(a.role=='KQ')&(a.method=='Tail k/N')]
b=a2.merge(bs,on=['estimator','run'],validate='1:1')
assert len(b)==len(bs)
np.testing.assert_allclose(b.rho_distance,b.abs_mean_rho,atol=1e-6)
print('files verified',d.run.nunique(),d.uid.nunique(),len(g),len(w))
print(lay.reset_index().query("estimator=='slope_mp'")[['cohort','role','runs','rho_distance','rho_trim','consistent','frac_near_02','near_best','early_abs','late_abs']].round(3).to_string(index=False))
print(af.query('method=="Tail k/N" & role=="KQ"')[['cohort','estimator','runs','positive','rho','rho_distance','tau_distance','dist_late','best_alpha']].round(3).to_string(index=False))

