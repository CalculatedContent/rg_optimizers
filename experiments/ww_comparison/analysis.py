"""Run from the directory containing the three normalized archives. No fitting to perplexity."""
import pandas as pd,numpy as np
from scipy.stats import kendalltau
from pathlib import Path
import os
pd.options.mode.copy_on_write=True
def save(d,f):
    tmp='tmp-'+f
    d.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':3} if f.endswith('gz') else None)
    os.replace(tmp,f)
inputs=[pd.read_csv(i+'.csv.gz',float_precision='round_trip') for i in ['pico','old','long']]
d=pd.concat(inputs,ignore_index=True)
d['run']=d.model.where(d.seed.eq('default'),d.model+' / '+d.seed)
assert (d.M>0).all() and (d.N>=d.M).all()
assert d.groupby('uid').ppl.nunique().max()==1
assert not d.duplicated('run step role estimator block'.split()).any()
d.loc[d.valid.eq(0),'alpha']=np.nan
assert d[d.valid.eq(1)][['D','k','er','alpha']].gt(0).all().all() and d.er.gt(0).all()
assert d.groupby(['uid','role','block']).er.nunique().eq(1).all()
runs=['family','run']
d=d.sort_values(runs+['step','role','block','estimator'])
d['step']=d.step.astype(int)
save(d.groupby(['family','run','estimator','role']).agg(snapshots=('uid','nunique'),rows=('valid','size'),valid=('valid','sum'),first=('step','min'),last=('step','max')).reset_index(),'coverage.csv')
d=d[d.step>0].copy()
save(d,'by_layer.csv.gz')
print(d.groupby('family').agg({'run':'nunique','uid':'nunique','valid':'sum'}),flush=True)
frozen=pd.read_csv('Shakespeare_rank_weights.csv').sort_values('rank_descending').weight.values
assert len(frozen)==36 and np.isclose(frozen.sum(),1)
rkeys=runs+['estimator','role']
keys=rkeys+['step','ppl']
# Weight the available block fits within a single checkpoint and estimator.
def means(x):
    x=x.sort_values(keys+['er','native','block'],ascending=[True]*len(keys)+[False,True,True]).reset_index(drop=True)
    g=x.groupby(keys,sort=False)
    ids=g.ngroup().values
    p=x.loc[~x.duplicated(keys),keys].reset_index(drop=True)
    size=np.bincount(ids)
    ok=x.valid.to_numpy(bool)
    count=np.bincount(ids,weights=ok).astype(int)
    p['total']=size;p['n']=count
    assert np.array_equal(p.index,ids[~x.duplicated(keys)])
    a=x.alpha.fillna(2).values
    k=np.where(ok,x.k.values,1.)
    M,N,D,r=x.M.values,x.N.values,np.where(ok,x.D.values,1.),x.er.values
    pos=np.arange(len(x))-np.repeat(size.cumsum()-size,size)
    n=size[ids]
    def bins(w):return np.bincount(ids,weights=w,minlength=len(p))
    def weight_avg(w,v):
        w=np.where(ok,w,0.)
        den=bins(w)
        return np.divide(bins(w*v),den,out=np.full(len(p),np.nan),where=den>0)
    def prof(t):return np.interp(t,np.linspace(0,1,37),np.r_[0,frozen.cumsum()])
    W=prof((pos+1)/n)-prof(pos/n)
    assert np.allclose(bins(W),1)
    tail=k/N
    conf=1/(D+.02)
    ct=k/M*conf
    methods=[
     ('Tail k/N',tail),('Confidence + tail',ct),('Inverse KS',1/D),('Effective rank',r),('ERWAM',W),
     ('Arithmetic',1.),('Tail k/M',k/M),('Root tail',np.sqrt(tail)),('Regularized KS',conf),
     ('Confidence x k/N',conf*tail),('Confidence x sqrt k',conf*np.sqrt(k)),('Precision proxy',k/(a-1)**2),
     ('Relative rank',r/M),('Root rank',np.sqrt(r)),('Confidence x rank',conf*r)]
    for name,w in methods:p[name]=weight_avg(w,a)
    p['RG geometric']=np.exp(weight_avg(1.,np.log(a)))
    p['Shifted geometric']=1+np.exp(weight_avg(1.,np.log(a-1)))
    p['Harmonic']=1/weight_avg(1.,1/a)
    p['Shifted harmonic']=1+1/weight_avg(1.,1/(a-1))
    p['Tail geometric']=np.exp(weight_avg(tail,np.log(a)))
    assert p.shape[1]==len(keys)+22
    for name in p.columns[-20:]:assert p[name].notna().equals(p.n.gt(0))
    return p
d['native']=d.role
raw=means(d)
pooled=means(d.assign(role='KQ'))
mnames=raw.columns[-20:].tolist()
wide=pd.concat([raw,pooled],ignore_index=True)
points=wide.melt(id_vars=keys+['n','total'],value_vars=mnames,var_name='method',value_name='alpha')
save(points,'points.csv.gz')
print('Saved curves',len(points),flush=True)
def rankcorr(x,y):
    # Within-column ranks on exact paired subsets, midranks for ties.
    x=pd.DataFrame(x).rank().to_numpy()
    y=pd.DataFrame(y).rank().to_numpy()
    x=x-x.mean(axis=0);y=y-y.mean(axis=0)
    den=np.sqrt((x*x).sum(axis=0)*(y*y).sum(axis=0))
    return np.divide((x*y).sum(axis=0),den,out=np.full(x.shape[1],np.nan),where=den>0)
def cors(g):
    y=g[mnames].to_numpy()
    x=g.ppl.values[:,None]
    return rankcorr(y,x),rankcorr(abs(y-2),x)
def summarise(wide):
    allrows=[]
    for key,group in wide.groupby(rkeys,sort=False):
        g=group[group.n>0].sort_values('step')
        if len(g)<3:continue
        best=group.loc[group.ppl.idxmin()]
        x=g.ppl.values;y=g[mnames].to_numpy();d2=abs(y-2)
        rho,dist=cors(g)
        r=pd.DataFrame(dict(zip(rkeys,key)),index=range(20))
        r['method']=mnames;r['steps']=len(group);r['usable']=len(g);r['best_step']=best.step;r['best_ppl']=best.ppl
        r['best_n']=best.n;r['total']=best.total
        r['best_alpha']=best[mnames].values.astype(float)
        r['rho']=rho;r['rho_distance']=dist
        r['tau']=[kendalltau(x,t).statistic for t in y.T]
        r['tau_distance']=[kendalltau(x,t).statistic for t in d2.T]
        nm=max(2,int(np.ceil(.2*len(g))))
        r['early_abs']=np.median(d2[:nm],axis=0);r['late_abs']=np.median(d2[-nm:],axis=0)
        r['near_fraction']=(d2<=.2).mean(axis=0)
        r['coverage']=group.n.sum()/group.total.sum()
        alt=[('full',group[group.n==group.total]),('late',g.iloc[nm:])]
        if key[0]=='DataDecide' and '150M' in key[1]:alt.append(('matched',g[g.step<=38157]))
        for label,v in alt:
            r['n_'+label]=len(v)
            if len(v)>=5:r['rho_'+label],r['dist_'+label]=cors(v)
        allrows.append(r)
    return pd.concat(allrows,ignore_index=True)
ag=summarise(wide)
save(ag,'means_by_run.csv')
print('Means verified',len(ag),flush=True)
def layers(d):
    from scipy.stats import rankdata
    def corr(x,y):
        q=rankdata(x);z=rankdata(y)
        if np.ptp(q)==0 or np.ptp(z)==0:return np.nan
        return np.corrcoef(q,z)[0,1]
    rows=[]
    for key,h in d.groupby(rkeys+['block'],sort=False):
        g=h[h.valid==1]
        x=g.ppl.values;y=g.alpha.values
        dist=np.abs(y-2)
        b=h.loc[h.ppl.idxmin()]
        r=dict(zip(rkeys+['block'],key))
        r.update(steps=len(h),n=len(g),best_step=b.step,best_alpha=b.alpha,coverage=len(g)/len(h))
        if len(g)>=5:
            l=max(2,int(np.ceil(len(g)*.2)))
            r.update(rho=corr(x,y),rho_distance=corr(x,dist),tau=kendalltau(x,y).statistic,tau_distance=kendalltau(x,dist).statistic,
                     early_abs=np.median(dist[:l]),late_abs=np.median(dist[-l:]),frac_near_01=np.mean(dist<=.1),frac_near_02=np.mean(dist<=.2),frac_near_03=np.mean(dist<=.3),late_median=np.median(y[-l:]))
        rows.append(r)
    return pd.DataFrame(rows)
layers=layers(d)
save(layers,'layer_trends.csv')
v=layers.dropna(subset=['rho_distance']).copy()
v['closer']=v.rho_distance.gt(0);v['falls']=v.rho.gt(0)
v['consistent']=v.frac_near_02.ge(.8)
v['near_best']=(v.best_alpha-2).abs().le(.2).astype(float).where(v.best_alpha.notna())
v['toward']=v.late_abs<v.early_abs
v['best_distance']=abs(v.best_alpha-2)
v['crosscheck']=(v.tau_distance>0)==v.closer
v['stronger']=v.rho_distance.gt(.3)
byrun=v.groupby(rkeys).agg(blocks=('block','size'),closer=('closer','mean'),falls=('falls','mean'),rho_distance=('rho_distance','median'),frac_near_01=('frac_near_01','mean'),frac_near_02=('frac_near_02','mean'),frac_near_03=('frac_near_03','mean'),consistent=('consistent','mean'),near_best=('near_best','mean'),toward=('toward','mean'),best_alpha=('best_alpha','median'),best_distance=('best_distance','median'),stronger=('stronger','mean'),crosscheck=('crosscheck','mean')).reset_index()
save(byrun,'layers_by_run.csv')
bf=byrun.groupby(['family','estimator','role']).median(numeric_only=True).reset_index()
save(bf,'layer_family.csv')
af=ag.groupby(['family','estimator','role','method']).median(numeric_only=True).reset_index()
save(af,'mean_family.csv')
for label,df in [('all',af),('without_ai2',af[af.family!='DataDecide'])]:
    q=df.groupby(['estimator','role','method']).median(numeric_only=True).reset_index()
    save(q,'family_balanced_'+label+'.csv')
print('Layers',len(layers),'with rank correlations',len(v),'input runs',d.run.nunique(),flush=True)

