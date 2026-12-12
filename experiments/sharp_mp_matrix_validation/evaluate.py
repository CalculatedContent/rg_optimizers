"""Frozen calibration-only decision rule, recorded before inspecting any holdout.
Usage: python evaluate.py ZIP_DIRECTORY OUTPUT_DIRECTORY
Does not change fit code or running workflows. Calibration summaries are not validation.
"""
import sys, json, zipfile, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
SRC, OUT = map(Path, sys.argv[1:3])
OUT.mkdir(parents=True, exist_ok=True)
NULLS = ['gaussian','uniform','student','lognormal_entries','correlated','spikes','lognormal_signal','bounded_signal']
POS = ['orthogonal_signal','additive_signal','multiplicative']
EXPECTED = 1550
KEYS = ['m','n','shard','case','rep','alpha_generator','fraction','scale']
records = []
for p in sorted(SRC.glob('*.zip')):
    with zipfile.ZipFile(p) as z:
        if 'fits.jsonl' not in z.namelist(): continue
        for l in z.read('fits.jsonl').splitlines():
            r=json.loads(l); f=r.pop('fits')
            for method in ('sharp','mp','lognormal','finite','pareto'):
                a=f.get(method) or {}
                for col in ('alpha','score','converged','posterior_k','bulk_weighted_ks','tail_weight','q','bulk_mean','k'):
                    r[method+'_'+col]=a.get(col)
                r[method+'_error']=a.get('error')
            records.append(r)
d=pd.DataFrame(records)
if d.empty: raise SystemExit('No matrix records')
if d.duplicated(KEYS).any(): raise ValueError('Duplicate matrix keys; deduplicate artifact copies explicitly')
if not ((d.shard.eq(0)) == d.split.eq('calibration')).all(): raise ValueError('Split mismatch')
if not d.case.isin(NULLS+POS).all(): raise ValueError('Unknown generator')
coverage=d.groupby(['m','n','shard','split']).size().rename('rows').reset_index()
coverage['expected']=EXPECTED
coverage.to_csv(OUT/'coverage.csv',index=False)
d['gain']=np.minimum(1-d.sharp_score/d.mp_score,1-d.sharp_score/d.lognormal_score)
d['eligible']=d.sharp_converged.eq(True)&d.mp_converged.eq(True)&d.lognormal_converged.eq(True)&(d.sharp_posterior_k>=12)&(d.sharp_bulk_weighted_ks<=.1)&np.isfinite(d.gain)
d['threshold']=np.nan
d['accepted']=False
thresholds=[]
for (m,n),x in d.groupby(['m','n']):
    cal=x[x.split=='calibration']
    if len(cal)!=EXPECTED: continue
    null=cal[cal.case.isin(NULLS)].copy()
    expected={k:(20 if k in ['spikes','lognormal_signal','bounded_signal'] else 10) for k in NULLS}
    if null.case.value_counts().to_dict()!=expected: raise ValueError('Incomplete null calibration')
    null['stat']=null.gain.where(null.eligible,-1)
    # Primary: maximum of class-specific empirical upper 95th percentiles.
    # Small calibration groups make this conservative but cannot guarantee true 5% FPR.
    per=null.groupby('case').stat.quantile(.95,interpolation='higher')
    th=max(0.,float(per.max()))
    thresholds.append(dict(m=m,n=n,threshold=th,**{k:float(v) for k,v in per.items()}))
    d.loc[x.index,'threshold']=th
    d.loc[x.index,'accepted']=x.eligible&(x.gain>th)
pd.DataFrame(thresholds).to_csv(OUT/'thresholds.csv',index=False)
def wilson(k,n):
    if not n:return (np.nan,np.nan)
    z=norm.ppf(.975);p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-half,mid+half
rates=[]
for keys,x in d[d.threshold.notna()].groupby(['split','m','n','case','scale']):
    k=int(x.accepted.sum());n=len(x);lo,hi=wilson(k,n)
    rates.append(dict(zip(['split','m','n','case','scale'],keys),accepted=k,n=n,rate=k/n,ci_low=lo,ci_high=hi))
pd.DataFrame(rates).to_csv(OUT/'acceptance_rates.csv',index=False)
# Quantify bias only for orthogonal planted signal. Generator alpha is not
# generally the spectral alpha of additive/multiplicative mixtures.
errors=[];rng=np.random.default_rng(8675309)
for keys,x in d[d.case=='orthogonal_signal'].groupby(['split','m','n','alpha_generator','fraction','scale']):
    for method in ['sharp','pareto']:
        vals=(x[method+'_alpha']-x.alpha_generator).to_numpy(float)
        valid=np.isfinite(vals)&x[method+'_converged'].eq(True).to_numpy()
        e=vals[valid]
        if len(e):
            b=e[rng.integers(len(e),size=(1000,len(e)))]
            bias=float(e.mean());rmse=float(np.sqrt(np.mean(e**2)))
            blo,bhi=np.quantile(b.mean(axis=1),[.025,.975])
            rlo,rhi=np.quantile(np.sqrt(np.mean(b*b,axis=1)),[.025,.975])
        else:bias=rmse=blo=bhi=rlo=rhi=np.nan
        errors.append(dict(zip(['split','m','n','alpha','fraction','scale'],keys),method=method,n=len(x),converged=len(e),bias=bias,rmse=rmse,bias_low=blo,bias_high=bhi,rmse_low=rlo,rmse_high=rhi))
pd.DataFrame(errors).to_csv(OUT/'orthogonal_errors.csv',index=False)
cols=[c for c in d if c.endswith('_converged')]
for c in cols:d[c]=d[c].eq(True)
d.groupby(['split','m','n','case'])[cols].agg(['sum','count']).to_csv(OUT/'convergence.csv')
# Keep all rows, including rejected, nonconverged, and incomplete fits.
d.to_csv(OUT/'matrix_results.csv',index=False)
