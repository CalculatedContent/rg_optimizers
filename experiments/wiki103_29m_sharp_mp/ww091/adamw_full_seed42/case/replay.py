"""Reproduce the two Modern-29M case studies from the pinned validation archive."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid
P=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else P.parent/'data'
def forward(v,c):
    # Appendix A. Real boundary of u=-1/v(z), using 40 population quantiles.
    alpha,f,ls,lr=v
    t=np.exp(ls)*np.r_[1,np.exp(lr-np.log1p(-(np.arange(40)+.5)/40)/(alpha-1))]
    w=np.r_[1-f,np.full(40,f/40)]
    w/=w.sum()
    a=np.unique(np.r_[np.geomspace(max(t[0]*1e-7,1e-12),t[-1]*(2+2*np.sqrt(c)),110),.96*t,t,1.04*t])
    delta=(a[:,None]/t-1)**2
    low=np.maximum(a*1e-13,1e-16)
    hi=np.full_like(a,np.sqrt(c*(w@t**2)))
    for _ in range(34):
        b=np.sqrt(low*hi)
        ok=c*(w/(delta+(b[:,None]/t)**2)).sum(1)>1
        low,hi=np.where(ok,b,low),np.where(ok,hi,b)
    u=a+1j*np.sqrt(low*hi)
    z=(u+c*(w*t*u[:,None]/(u[:,None]-t)).sum(1)).real
    h=-1/u
    J=-z*h-np.log(h)+c*(w*np.log(1+h[:,None]*t)).sum(1)
    F=np.clip(-(J.imag+(1-c)*np.pi)/(np.pi*c),0,1)
    ix=np.argsort(z)
    return z[ix],np.maximum.accumulate(F[ix])
def mp(x,s):
    q,mu,p,t,a=s.fit_q,s.fit_bulk_mean,s.fit_tail_weight,s.onset,s.alpha
    th=np.linspace(0,np.pi,1025)
    g=1+q-2*np.sqrt(q)*np.cos(th)
    y=cumulative_trapezoid(2*np.sin(th)**2/(np.pi*g),th,initial=0)
    return (1-p)*np.interp(np.sqrt(x/mu),np.sqrt(g),y/y[-1])+p*(1-np.maximum(x/t,1.)**(1-a))
def rmse(v):return np.mean(v*v)**.5
def main():
    for sha,f in map(str.split,(D/'SHA256SUMS').read_text().splitlines()):
        if f in ('spectra.npz','layers.csv','refits.csv.gz'):
            assert hashlib.sha256((D/f).read_bytes()).hexdigest()==sha
    L=pd.read_csv(D/'layers.csv',float_precision='round_trip')
    R=pd.read_csv(D/'refits.csv.gz',float_precision='round_trip')
    rows=[]; trials=[]
    for name in ['L3_K','L5_MLP_OUT']:
        x=np.sort(np.load(D/'spectra.npz')[name])
        n=len(x); scale=np.median(x); u=(np.arange(n)+.5)/n
        B=L[L.matrix==name].set_index('method')
        m,s,h=[B.loc[i] for i in ['WWFit','Slope_MP','Silverstein']]
        c=h.fit_q
        v=np.array([h.alpha,h.fit_population_fraction,np.log(h.fit_population_scale/scale),np.log(h.fit_population_onset_ratio)])
        def cdf(z,v):
            grid,y=forward(v,c)
            return np.interp(z/scale,grid,y,left=0,right=1)
        for r in [m,s,h]:
            sub=R[(R.matrix==name)&(R.method==r.name)].sort_values('rep')
            assert list(sub.rep)==list(range(360))
            if r.name==m.name: hashes=sub.sample_sha256.tolist()
            assert hashes==sub.sample_sha256.tolist()
            tail=x[-int(r.k_test):]; F=1-(tail[1:]/tail[0])**(1-r.alpha)
            j=np.arange(len(F))/len(F)
            ks=max((F-j).max(),(j+1/len(F)-F).max())
            assert np.isclose(ks,r.ks)
            good=sub[sub.test_status=='ok']
            hits=(good.ks>=r.ks).sum(); fail=360-len(good)
            assert hits==r.exceed and fail==r.failed
            assert np.allclose([(1+hits)/361,(1+hits+fail)/361],[r.p_lower,r.p_upper])
            row=dict(matrix=name,method=r.name,alpha=r.alpha,tested=int(r.k_test),cutoff=r.test_cutoff,tail_KS=ks,hits=hits,failed=fail,p_low=r.p_lower,p_high=r.p_upper)
            if r.name!=m.name:
                pred=mp(x,s) if r.name==s.name else cdf(x,v)
                row.update(full_RMSE=rmse(pred-u),full_KS=max(abs(pred-u))+.5/n)
                assert abs(row['full_RMSE']-r.fit_cdf_rmse)<1e-5
            rows.append(row);print(row,flush=True)
        edges=np.geomspace(x.min()*.999,x.max()*1.001,25)
        mid=np.sqrt(edges[1:]*edges[:-1]); dx=np.diff(edges)
        obs=np.histogram(x,edges)[0]/n/dx
        pd.DataFrame(dict(left=edges[:-1],right=edges[1:],observed=obs,slope=np.diff(mp(edges,s))/dx,silver=np.diff(cdf(edges,v))/dx)).to_csv(P/(name+'.csv'),index=False)
        pd.DataFrame(dict(x=x,emp=u,slope=mp(x,s),silver=cdf(x,v))).to_csv(P/(name+'_cdf.csv'),index=False)
        # Within the covariance family only, fix alpha and re-fit the other three parameters.
        for alpha in [m.alpha,s.alpha,h.alpha]:
            best=np.inf
            for start in [v[1:],[.25,np.log(x[:int(.75*n)].mean()/scale),np.log(1.5)],[.5,0.,0.1]]:
                def res(p): return cdf(x,np.r_[alpha,p])-u
                opt=least_squares(res,start,bounds=([.001,np.log(.1*x[0]/scale),0],[.999,np.log(2*x[-1]/scale),np.log(20)]),diff_step=.0001,max_nfev=150)
                if rmse(opt.fun)<best:
                    best=rmse(opt.fun); pars=opt.x
            trials.append([name,alpha,best,*pars]); print(trials[-1],flush=True)
    pd.DataFrame(rows).to_csv(P/'results.csv',index=False)
    pd.DataFrame(trials,columns=['matrix','fixed_alpha','rmse','fraction','log_relative_scale','log_ratio']).to_csv(P/'profile.csv',index=False)
if __name__=='__main__':main()
