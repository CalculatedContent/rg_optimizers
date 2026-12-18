"""Rebuild Modern-29M matched means and diagnostics from the new fits and archived mode statistics."""
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd

M=['WWFit','Slope_MP','Silverstein','Thamm_MLE']
def read(f):
    return pd.read_csv(f,float_precision='round_trip')
def emit(out,name,data):
    df=pd.DataFrame(data)
    df.to_csv(out/(name+'.csv'),index=False)
    if name in ['weighted','coverage','vectors','kq_validation']:
        print(name,df.round(5).to_string(index=False),sep='\n')
    return df

def check_records(l,sel,raw):
    for t in l.itertuples():
        key=f'{t.source}_{t.step}_{t.matrix}'
        x=np.sort(raw[key])[::-1]
        assert hashlib.sha256(x[::-1].astype('<f8').tobytes()).hexdigest()==t.spectrum_sha256
        if t.fit_status!='ok':
            assert t.test_status!='ok'
            continue
        ids=sel[key][t.method]
        assert len(set(ids))==len(ids)==t.k_keep
        if ids:
            assert np.isclose(x[ids].sum()/x.sum(),t.energy_keep)
            tr=np.cumsum(np.log(x/x.mean()))
            neg=np.flatnonzero(tr<0)
            assert int(neg[0]+1 if len(neg) else len(x))==t.erg_rank_old
            good=x[x>x[0]*1e-12]
            tr=np.cumsum(np.log(good)-np.log(t.onset)-1/(t.alpha-1))
            tr[np.abs(tr)<1e-9]=0
            hit=np.flatnonzero((tr[:-1]>=0)&(tr[1:]<0))
            assert np.isclose(hit[0]+2 if hit.size else np.nan,t.erg_rank_new,equal_nan=True)
        k=int(t.k_test)
        if k>=2 and np.isfinite(t.ks):
            y=x[:k]; i=np.arange(1,k)
            p=1-(y[-2::-1]/y[-1])**(1-t.alpha)
            assert np.isclose(max((p-(i-1)/(k-1)).max(),(i/(k-1)-p).max()),t.ks)
            resid=np.log((np.arange(k)+.5)/k)-(1-t.alpha)*np.log(y/t.test_cutoff)
            assert np.isclose(np.sqrt(np.mean(resid**2)),t.loglog_rmse)
        if t.method=='Silverstein':
            assert t.fit_init_source=='sharp_mp' and t.fit_objective=='cdf' and not t.bound

def vectors(d,out,ids,sel):
    path=d/'modes.csv.gz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='0de36f475976501a30c8ee6ac02641f3372cd96e22ca257d9da9af9381f6851a'
    m=read(path)
    assert len(m)==26880 and m.valid.all()
    m=m[m.matrix.isin(ids)].copy()
    assert np.allclose(m.pr*m.ipr,1) and np.allclose(m.pr_normalized,m.pr/m.dimension)
    # Repeat Gaussian null calibration for all eligible non-embedding projection sizes.
    thresholds=json.loads((d/'null_thresholds.json').read_text())
    for dim in m.dimension.unique():
        dim=int(dim)
        rng=np.random.default_rng(np.random.SeedSequence([81731,dim,4096]))
        p=rng.standard_normal((4096,dim))**2
        p/=p.sum(axis=1)[:,None]; s=np.sqrt(p)
        ipr=(p**2).sum(axis=1)
        vals=dict(entropy=-(p*np.log(p)).sum(axis=1)/np.log(dim),ww_localization=s.sum(axis=1)/s.max(axis=1),
                  max_mass=p.max(axis=1),ww_participation=ipr**(-.25),ipr=ipr,pr=1/ipr,pr_normalized=1/(dim*ipr))
        for col,v in vals.items():
            lo,hi=np.quantile(v,[.05,.95])
            assert np.allclose([lo,hi],thresholds[str(dim)][col])
            mask=m.dimension==dim
            if col in ('pr','pr_normalized'):continue
            label=col.removeprefix('ww_')
            m.loc[mask,label+'_low']=m.loc[mask,col]<lo
            m.loc[mask,label+'_high']=m.loc[mask,col]>hi
    m['localized_any']=m.entropy_low|m.participation_low|m.localization_low|m.max_mass_high
    a,b=[m[m.side==side].set_index(['matrix','mode']).sort_index() for side in ('u','v')]
    assert a.index.equals(b.index)
    vv=[];kept={}
    for method in M:
        masks={key:set(sel['validation_43452_'+key][method]) for key in ids}
        mask=np.array([i in masks[key] for key,i in a.index])
        kept[method]=mask
        for name,sub in [('selected',mask),('omitted',~mask)]:
            u,v=a[sub],b[sub]
            either=u.entropy_high|v.entropy_high
            row=dict(method=method,group=name,modes=len(u),either=int(either.sum()),both=int((u.entropy_high&v.entropy_high).sum()),either_per_1k=1000*either.mean())
            for side,y in [('u',u),('v',v)]:
                for var in ['entropy','pr','pr_normalized','ipr','max_mass']:
                    row[side+'_'+var]=y[var].mean()
                row[side+'_high']=y.entropy_high.sum()
                row[side+'_localized']=y.localized_any.sum()
            vv.append(row)
    emit(out,'vectors',vv)
    common=np.stack([kept[i] for i in M[:3]])
    print('Shared top modes',common.all(axis=0).sum(),'union',common.any(axis=0).sum())

def main():
    d,out=map(Path,sys.argv[1:3])
    source=read(out/'fits.csv')
    raw=np.load(out/'spectra.npz')
    sel=json.loads((out/'membership.json').read_text())
    assert len(source)==4*len(sel)==4*len(raw)
    assert not source.duplicated(['matrix','method','source','step']).any()
    check_records(source,sel,raw)
    info=json.loads((out/'provenance.json').read_text())
    hist=read(d/'history.csv');hist=hist[hist.saved & (hist.step>0)]
    pp=[]
    for f,step in [('train_full_ppl',45500),('validation_ppl',43452),('test_ppl',42542)]:
        r=hist.loc[hist[f].idxmin()]
        assert int(r.step)==step
        pp.append(dict(metric=f,step=step,perplexity=r[f]))
    emit(out,'checkpoint_metadata',pp)
    coverage=[];weighted=[];roles=[];cutoffs=[]
    for (kind,st),layer in source.groupby(['source','step']):
        df=layer[layer.role!='EMBED'].copy()
        key=dict(source=kind,step=st,available=df.matrix.nunique())
        if not info['partial'] or kind=='validation':
            assert key['available']==42
        ok=df.pivot(index='matrix',columns='method',values='test_status').eq('ok')
        ids=ok.index[ok[M].all(axis=1)]
        df['matched']=df.matrix.isin(ids)
        df['old']=df.erg_gap_old.abs()
        df['new']=df.erg_gap_new.abs()
        b=df[df.matched].copy()
        b['w']=b.k_test/b[['rows','cols']].min(axis=1)/(b.ks+.02)
        for method in M:
            t=df[df.method==method]
            v=b[b.method==method]
            coverage.append(dict(**key,method=method,fit=(t.fit_status=='ok').sum(),eligible=(t.test_status=='ok').sum(),
                                 failed=(t.fit_status!='ok').sum(),short=(t.test_status=='short_tail').sum(),matched=len(ids)))
            row=dict(**key,method=method,N=len(v),mean_signed_erg_gap=v.erg_gap_new.mean(),n_signed=v.erg_gap_new.count())
            for role in ['model','K','Q']:
                c=v if role=='model' else v[v.role==role]
                row[role+'_weighted']=np.average(c.alpha,weights=c.w) if len(c) else np.nan
                row[role+'_mean']=c.alpha.mean()
                row[role+'_n']=len(c)
            weighted.append(row)
            for role in ['all',*sorted(df.role.unique())]:
                c=v if role=='all' else v[v.role==role]
                roles.append(dict(**key,method=method,group=role,N=len(c),**c[['alpha','k_test','k_keep','ks','loglog_rmse','energy_keep','old','new']].median().to_dict()))
        if kind=='validation':
            assert len(layer)==4*43
            vectors(d,out,ids,sel)
            emit(out,'kq_validation',df[df.role.isin(['K','Q'])][['matrix','method','alpha','k_test','k_keep','ks','loglog_rmse','energy_keep','erg_gap_old','erg_gap_new']])
            emit(out,'matched_validation',b)
        for mat,m in df.groupby('matrix'):
            s=m.set_index('method')
            mp=s.loc['Slope_MP']; h=s.loc['Silverstein']
            x=np.sort(raw[f'{kind}_{st}_{mat}'])[::-1]
            j=int(mp.k_test) if np.isfinite(mp.k_test) else 0
            cutoffs.append(dict(source=kind,step=st,matrix=mat,matched=mat in ids,ww_alpha=s.loc['WWFit','alpha'],ww_k=s.loc['WWFit','k_test'],
                                mp_onset=mp.onset,mp_threshold=mp.test_cutoff,mp_k=j,mp_keep=mp.k_keep,
                                mle_min_obs=1+j/np.log(x[:j]/x[j-1]).sum() if j>=2 else np.nan,
                                mle_at_u=1+j/np.log(x[:j]/mp.test_cutoff).sum() if j>=2 else np.nan,
                                mp_alpha=mp.alpha,silver_alpha=h.alpha,silver_k=h.k_keep,silver_cutoff=h.test_cutoff,
                                silver_onset=h.onset,silver_alpha_shift=h.alpha-mp.alpha,silver_status=h.test_status))
    emit(out,'coverage',coverage);emit(out,'weighted',weighted);emit(out,'role_medians',roles);emit(out,'cutoffs',cutoffs)
    print('Verified all selected ranks, KS, log-survival errors, trace-log crossings and checkpoint fingerprints')
if __name__=='__main__':main()
