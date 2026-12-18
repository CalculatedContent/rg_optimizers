"""Compute observed rank and density checks at each inferred tail boundary, without optimizing the diagnostic."""
from pathlib import Path
import numpy as np
import pandas as pd
from weightwatcher.WW_sharp_mp import frobenius_erg,sharp_mp_erg
import json,sys
D=Path('dyadic')
OUT=D/'rank'/'out'
def ols(x,y):
    xx=x-x.mean()
    yy=y-y.mean()
    b=xx@yy/(xx@xx)
    return b,np.sqrt(np.mean((yy-b*xx)**2))
def checks(x,t):
    # x descending. Exclude the threshold for conditional AD and Hill's MLE.
    v=x[x>t]; h=len(v)
    r=dict(h=h,threshold=t)
    if h<10:return r
    z=np.log(v/t)
    order=np.log((np.arange(h)+.5)/h)
    b,rmse=ols(order,z)
    c,cr=ols(z,order)
    p=1+h/z.sum()
    # Equal log-width density histogram with a variable number of occupied cells.
    bins=np.linspace(0,z.max(),max(5,min(24,round(h**.5)))+1)
    counts=np.histogram(z,bins=bins)[0]
    mask=counts>0
    r.update(alpha_order=1-1/b,alpha_ccdf=1-c,alpha_mle=p,
              logrank_rmse=rmse,logccdf_rmse=cr,logspan=z[0],bins=len(counts),occupied=mask.sum())
    if mask.sum()>=4:
        mid=(bins[:-1]+bins[1:])/2
        pdf=np.log(counts[mask]/(h*np.diff(np.exp(bins))[mask]))
        slope,res=ols(mid[mask],pdf)
        r.update(alpha_pdf=-slope,logpdf_rmse=res)
    return r
def score(a,h,x,t):
    if h<10:return {}
    z=np.log(x[:h]/t)
    ks=-np.expm1((1-a)*z[::-1])
    cond=np.clip(ks,1e-12,1.-1e-12)
    return dict(alpha_logccdf_rmse=np.sqrt(np.mean((np.log((np.arange(h)+.5)/h)+(a-1)*z)**2)),
                cond_KS=np.max(np.abs(ks-(np.arange(h)+.5)/h))+.5/h,
                cond_AD=max(0.,-1.-np.sum((2*np.arange(h)+1)*(np.log(cond)+np.log1p(-cond[::-1])))/h**2))
def collect(starts):
    for f in sorted((D/'tail/out').glob('*.csv.gz')):
        a=pd.read_csv(f,float_precision='round_trip').query("suite=='real' and status=='ok'").copy()
        if len(a):yield f.name.split('.')[0],a
    for f in (D/'out').glob('matrices_*.csv'):
        a=pd.read_csv(f)
        a['rank']=a.k.round()
        yield 'grid_'+a.rule.iloc[0],a
    for key,a in pd.read_csv(D/'logbands/fits.csv.gz').groupby('method'):
        if key=='AD':continue
        a=a.copy();a['rank']=a.k.round()
        yield 'grid_'+key,a
    for f in sorted(starts.glob('starts_*.csv.gz')):
        a=pd.read_csv(f).query("status=='ok'").copy()
        yield 'WW_'+a.method.iloc[0],a
def main(starts):
    OUT.mkdir(exist_ok=True)
    data={k:np.array(v)[::-1] for group in ('atlas','extra') for k,v in json.loads((D/(group+'.json')).read_text()).items()}
    meta=pd.read_csv(D/'out/matrices_AD.csv').set_index('label')
    assert set(data)==set(meta.index) and len(data)==1768
    cache={}
    allrows=[]
    for method,a in collect(starts):
        records=[]
        for r in a.itertuples():
            if r.label not in data or not np.isfinite(r.alpha):continue
            x=data[r.label];v=x[x>1e-12*x.max()];k=int(r.rank)
            if len(v)<20:continue
            if method.startswith('Slope_'):
                onset=r.xmin
                t=max(onset,r.mu*(1+np.sqrt(r.q))**2)
            elif method.startswith('MLE_'):
                onset=t=v[k-1]
            else:
                onset=r.onset
                t=v[k-1] if 0<k<=len(v) else np.nan
            key=r.label,t
            if key not in cache:cache[key]=checks(v,t)
            diag=cache[key];h=diag['h']
            old=frobenius_erg(x,k)['ERG_gap_old'];new=sharp_mp_erg(x,r.alpha,onset,k)['ERG_gap']
            rec=dict(label=r.label,method=method,alpha=r.alpha,rank=k,n=len(x),onset=onset,
                     old_gap=old,new_gap=new,energy=x[:k].sum()/x.sum(),residual_F=np.sqrt(x[k:].sum()/x.sum()),
                     **diag,**score(r.alpha,h,v,t))
            records.append(rec)
        q=pd.DataFrame(records)
        q.to_csv(OUT/(method+'.csv.gz'),index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
        allrows.append(q)
    z=pd.concat(allrows,ignore_index=True).merge(meta[['family','stage','role','cohort','width']],left_on='label',right_index=True,validate='many_to_one')
    assert not z.duplicated(['method','label']).any()
    z['abs_old']=z.old_gap.abs();z['abs_new']=z.new_gap.abs()
    z['order_diff']=(z.alpha_order-z.alpha).abs()
    z['near2']=(z.alpha-2).abs()<=.10000000001
    kq=z[z.role.isin(['K','Q'])]
    def stats(label,rows):
        for method,f in rows.groupby('method'):
            d=f[f.h>=10];q=d[d.alpha<2]
            yield dict(cohort=label,method=method,n=len(f),n10=len(d),below2=len(q),cross2=(q.alpha_order>=2).sum(),
                near2=f.near2.sum(),valid_new=f.new_gap.count(),median_gap_old=f.abs_old.median(),median_gap_new=f.abs_new.median(),
                **{key:d[key].median() for key in ['alpha','alpha_mle','alpha_order','alpha_ccdf','alpha_pdf','order_diff','logccdf_rmse','logpdf_rmse','alpha_logccdf_rmse','cond_KS','cond_AD']})
    summary=[]
    for label,rows in [('all',z),('square',z[z.width==z.n]),('rectangular',z[z.width!=z.n]),('KQ',kq),('atlas',z[z.cohort=='atlas']),*z.groupby('family')]:
        summary.extend(stats(label,rows))
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False,float_format='%.8g')
    z[z.label=='K1'].to_csv(OUT/'muon_K1.csv',index=False,float_format='%.10g')
    d=z[z.cohort=='atlas']
    sel=['MLE_native','Slope_native','WW_default','WW_drop2','WW_dyadic','WW_AD','WW_mle','WW_slope']
    keep=d[d.method.isin(sel)&(d.h>=10)].groupby('label').method.nunique()
    matched=d[d.method.isin(sel)&d.label.isin(keep[keep==len(sel)].index)]
    pd.DataFrame(list(stats('eligible_at_all_eight_thresholds',matched))).to_csv(OUT/'matched.csv',index=False,float_format='%.8g')
    print('rows',len(z),'labels',z.label.nunique(),'kq',kq.label.nunique(),'methods',z.method.nunique(),'matched',len(matched)//len(sel))
    print(pd.DataFrame(summary).query("cohort=='KQ' and method in @sel").to_string(index=False))
if __name__=='__main__':
    expected=2.35
    a=np.arange(1,129)-.5
    x=(a/128)**(-1/(expected-1))
    test=checks(x,1.)
    assert abs(test['alpha_order']-expected)<1e-10 and abs(test['alpha_ccdf']-expected)<1e-10
    assert checks(x,x[9])['h']==9
    main(Path(sys.argv[1]) if len(sys.argv)>1 else D/'starts/atlas')
