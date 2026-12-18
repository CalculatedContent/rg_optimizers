"""Refit the Modern-29M examples with the exact 0.9.3 estimators.
No cached fit outputs, empirical bootstrap p-values or previously fitted curves are used.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import sys, hashlib, json
import numpy as np
import scipy, pandas as pd
from scipy.optimize import least_squares
from weightwatcher import WW_sharp_mp as mp, WW_silverstein as ss, WW_powerlaw as pl, WW_fit_backends as fb, constants as cs
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else P.parent/'data'
PIN='13301de90abbefe97aafc47989fe060d699aea3b'
ids={mp:'5f0246da1fb33c9d004fffa6a1e6f47e63443665',ss:'106fac28e9a5cf6445df6493b644f66d0cd6c2e3',fb:'1046f64102f824cd123f1498a16d88f9ada64bfd',pl:'d44fc97f174d13d2248d5197e5bdcc318b60c0ce',cs:'c00276e1dcce0cddd13590fba546389bd8d6ad41'}
for mod, h in ids.items():
    b=Path(mod.__file__).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==h
sha=hashlib.sha256((D/'spectra.npz').read_bytes()).hexdigest()
assert sha=='ff34bc9175c45af30f4800fcbea819cbcee78646dc56dec4cf42675af72e53c3'
def rmse(x):return float(np.mean(x*x)**.5)
def stats(F,mid):
    return dict(full_RMSE=rmse(F-mid),full_KS=max(abs(F-mid))+.5/len(mid))
def main():
    allrows=[];fixed=[];checks=[];counts=[];profile=[]
    for name,shape,z in [('L3_K',(128,384),2.20),('L5_MLP_OUT',(384,1024),10.)]:
        x=np.sort(np.load(D/'spectra.npz')[name])
        n=len(x); c=n/shape[1]; scale=np.median(x); mid=(np.arange(n)+.5)/n
        m=pl.pl_fit(data=x[x>cs.EVALS_THRESH],pl_package='ww')
        s=mp.fit_sharp_mp(x,shape,backend='cpu')
        h=ss.fit_silverstein(x,shape,backend='cpu')
        assert h['init_source']=='sharp_mp' and np.isclose(h['init_raw'],s['alpha'])
        assert h['excluded_modes']==0 and h['converged'] and s['converged']
        ed=s['bulk_mean']*(1+np.sqrt(s['q']))**2
        u=max(ed,s['tail_onset'])
        def slope(y):
            a=mp.mp_values(np.asarray(y),s['q'],s['bulk_mean'])[0]
            b=mp.tail_values(np.asarray(y),'sharp',s['alpha'],s['tail_onset'],1.)[0]
            return (1-s['tail_weight'])*a+s['tail_weight']*b
        def silver(y,fit=h):
            return np.interp(y,fit['cdf_x'],fit['cdf'],left=0.,right=1.)
        fits=[('WWFit',m.alpha,m.xmin,m.xmin,int((x>=m.xmin).sum()),None),
              ('Slope_MP',s['alpha'],s['tail_onset'],u,int((x>=u).sum()),slope),
              ('Silverstein',h['alpha'],h['population_onset'],h['empirical_cutoff'],int(h['k']),silver)]
        for method,alpha,onset,cut,k,fn in fits:
            row=dict(matrix=name,method=method,alpha=alpha,onset=onset,cutoff=cut,tested=k,min_test=x[-k],
                     retained=s['posterior_k'] if method=='Slope_MP' else k,
                     tail_KS=mp.selected_tail_ks(x[-k:],alpha))
            if fn:
                row.update(stats(fn(x),mid))
                assert np.isclose(row['full_RMSE'], (s if method=='Slope_MP' else h)['cdf_rmse'])
            allrows.append(row); print(row,flush=True)
        km=int((x>=m.xmin).sum())
        counts.append([name,z,int((x>z).sum()),km*(z/m.xmin)**(1-m.alpha),n*(1-slope(z)),n*(1-silver(z))])
        edges=np.geomspace(x.min()*.999,x.max()*1.001,25); dx=np.diff(edges)
        obs=np.histogram(x,edges)[0]/n/dx
        pd.DataFrame(dict(left=edges[:-1],right=edges[1:],observed=obs,slope=np.diff(slope(edges))/dx,silver=np.diff(silver(edges))/dx)).to_csv(P/(name+'.csv'),index=False)
        pd.DataFrame(dict(x=x,emp=mid,slope=slope(x),silver=silver(x))).to_csv(P/(name+'_cdf.csv'),index=False)
        for label,kwargs in [('default',None),('single',dict(init={'local_search':False})),('alpha_center_2.4',dict(init={'alpha':2.4}))]:
            f=h if kwargs is None else ss.fit_silverstein(x,shape,**kwargs)
            checks.append(dict(matrix=name,variant=label,mp_edge=ed,mp_mass=s['tail_weight'],
                           mp_scale=s['bulk_mean'],**{k:v for k,v in f.items() if np.isscalar(v)}))
        for src,a,*_ in fits:
            f=ss.fit_silverstein(x,shape,fix_alpha=True,init={'alpha':float(a)})
            assert np.isclose(f['alpha'],a) and f['n_starts']==7
            fixed.append(dict(matrix=name,source=src,alpha=a,**{k:f[k] for k in
                ('cdf_rmse','cdf_ks','tail_ks','population_fraction','population_onset_ratio',
                 'population_scale','population_onset','k','tail_count','n_starts','n_valid_starts','cost')}))
            print(fixed[-1],flush=True)
            # Secondary historical RMSE sensitivity. The model and forward grid are
            # those of 0.9.3 but the loss/search protocol is kept separate.
            lo=[.001, np.log(max(.1*x[0]/scale,1e-10)),0.]
            hi=[.999, np.log(2*x[-1]/scale),np.log(20.)]
            def res(p):
                r,cf,_,_,valid=ss._evaluate(np.r_[a,p],x/scale,c,np,objective='cdf')
                return cf-mid if valid else np.full(n,8.)
            for i,start in enumerate([[h['population_fraction'],np.log(h['population_scale']/scale),np.log(h['population_onset_ratio'])],
                                      [.25,np.log(x[:int(.75*n)].mean()/scale),np.log(1.5)],
                                      [.5,0.,.1]]):
                opt=least_squares(res,start,bounds=(lo,hi),diff_step=.0001,max_nfev=150)
                profile.append(dict(matrix=name,source=src,alpha=a,start=i+1,converged=bool(opt.success and rmse(opt.fun)<1),
                                  rmse=rmse(opt.fun),fraction=opt.x[0],scale=np.exp(opt.x[1])*scale,ratio=np.exp(opt.x[2])))
    pd.DataFrame(counts,columns=['matrix','threshold','measured','WWFit','Slope_MP','Silverstein']).to_csv(P/'counts.csv',index=False)
    for rows,fname in [(allrows,'results'),(fixed,'profile'),(checks,'starting_points'),(profile,'rmse_sensitivity')]:
        pd.DataFrame(rows).to_csv(P/(fname+'.csv'),index=False)
    (P/'provenance.json').write_text(json.dumps(dict(ww=PIN,spectra=sha,
        git_blobs={Path(k.__file__).name:h for k,h in ids.items()},numpy=np.__version__,scipy=scipy.__version__,python=sys.version),indent=2)+'\n')
if __name__=='__main__':main()
