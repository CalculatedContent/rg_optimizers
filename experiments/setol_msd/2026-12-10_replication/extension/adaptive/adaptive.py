"""Exploratory model comparison using a calibrated pure MP check."""
from calibration import *
from functools import lru_cache
from scipy.optimize import brentq
import sys
sys.path.insert(0,str(HERE.parent.parent/'mnist'))
from scan import ww,scan
from weightwatcher_msd import grid,fit_spectra,multiscale
SHAPES=['same','ambient','censored']
@lru_cache
def precompute(m,n):
    cfg=pd.read_csv(HERE/'calibration.csv').set_index(['M','N']).loc[m,n]
    k=np.arange(4,m-m//4+1)
    b=m-k;p=b/m;c=m/n;i=np.arange(1,m+1)
    th=np.linspace(0,np.pi,32769)
    F=mp_cdf(1+c-2*np.sqrt(c)*np.cos(th),c)
    u=np.interp(p,F,th)
    truncated_mean=(u-np.sin(u)*np.cos(u))/(np.pi*p)
    return k,b,p[:,None],truncated_mean,c,i,float(cfg.null_95)
def fit(x,n):
    """All M positive eigenvalues of the shorter Gram. The long dimension is n."""
    x=np.sort(np.asarray(x,dtype=float))[::-1]
    assert x.ndim==1 and (x>0).all() and len(x)<=n and np.all(np.diff(x)<0)
    m=len(x)
    k,b,p,t,c,i,null=precompute(m,n)
    y=x[::-1];mu=y.cumsum()[b-1]/b
    def D(f,j):
        return np.where(i<=j,np.maximum(f-(i-1)/j,i/j-f),0).max(axis=1)
    pr=y[None,:]/mu[:,None]
    bg=np.array([D(mp_cdf(pr,c),b[:,None]),
                 D(mp_cdf(pr,b[:,None]/n),b[:,None]),
                 D(np.minimum(mp_cdf(pr*t[:,None],c)/p,1),b[:,None])])
    d0=D(mp_cdf(y[None,:]/y.mean(),c),m)[0]
    h=np.log(x)
    z=h.cumsum()[k-1]-k*h[k-1]
    beta=k/z
    d_tail=D(np.exp(-beta[:,None]*np.maximum(h[None,:]-h[k-1,None],0)),k[:,None])
    # CDF counting fluctuations scale roughly like log B for correlated MP eigenvalues
    # and sqrt(k) for an iid Pareto tail. The relative weights are heuristic.
    cost=(b*bg/(.5*np.log(b)))**2 + (d_tail*np.sqrt(k)/.7)**2
    a,j=np.unravel_index(np.argmin(cost),cost.shape)
    candidates=np.where(cost.min(0)<=cost[a,j]+1)[0]
    kr=k[j]; yes=d0>null
    lb,lj=np.unravel_index(np.argmin(bg),bg.shape)
    lo=k[lj]
    lr=np.where(bg.min(0)<=bg[lb,lj]+1/b[lj])[0]
    return dict(k_joint=kr if yes else 0,k_lower=lo if yes else 0,
                low_family=SHAPES[lb] if yes else 'white-compatible',low_forced=lo,
                alpha_lower=1+(lo-2)/z[lj] if yes else np.nan,
                lower_lo=k[lr[0]],lower_hi=k[lr[-1]],lower_span=k[lr[-1]]-k[lr[0]],
                lower_bulk_D=bg[lb,lj],lower_tail_D=d_tail[lj],
                k_fixed=k[bg[0].argmin()] if yes else 0,
                selected=SHAPES[a] if yes else 'white-compatible',k_forced=kr,
                alpha_joint=1+beta[j] if yes else np.nan,
                alpha_bias_corrected=1+(kr-2)/z[j] if yes else np.nan,
                d0=d0,null95=null,bulk_ks=bg[a,j],tail_ks=d_tail[j],cost=cost[a,j],
                k_low=k[candidates[0]],k_high=k[candidates[-1]],span=k[candidates[-1]]-k[candidates[0]],
                mismatch=(b[j]*bg[a,j]>2*np.log(b[j]) or d_tail[j]*np.sqrt(kr)>1.5))
def run(args):
    family,m,n,k,a,count=args
    rng=np.random.default_rng([188751,(['white','smooth']+SHAPES+['mild','unequal']).index(family),m,n,k,round(100*a)])
    X=[];obs=[]
    for j in range(count):
        B=m-k
        if family in SHAPES or family in ["mild","unequal"]:
            d=m if family=='censored' else B
            N=round(d*n/m) if family in ['same','mild','unequal'] else n
            G=rng.standard_normal((d,N))/np.sqrt(N)
            if family=='mild':G*=np.exp(.10*rng.standard_normal((d,1)))
            if family=='unequal':G*=np.exp(.25*rng.standard_normal((d,1)))
            bulk=np.linalg.eigvalsh(G@G.T)[:B]
            y=np.sort(np.r_[bulk,bulk[-1]*rng.random(k)**(-1/(a-1))])[::-1]
        else:
            G=rng.standard_normal((m,n))/np.sqrt(n)
            if family=='smooth':G[:k]*=rng.random((k,1))**(-.5/(a-1))
            y=np.linalg.svd(G,compute_uv=False)**2
        X.append(y)
        obs.append(dict(family=family,M=m,N=n,planted=k,truth=a if family!='white' else np.nan,rep=j,**fit(y,n)))
    X=np.stack(X);t=pd.DataFrame(obs)
    if m==128:
        w=ww(X);t['k_WW']=w['k_clip'];t['alpha_WW']=w['clip']
    else:t['alpha_WW'],_,t['k_WW']=scan(X)
    sc=fit_spectra(X,m/n)[:,2]
    t['alpha_MSD']=[multiscale(y,m/n,.05/s)[-1,-1] for y,s in zip(X,sc)]
    return t
def summarize(d,columns):
    data=[]
    for key,g in d.groupby(columns):
        k=g.planted
        x=dict(zip(columns,key))
        x.update(draws=len(g),white_calls=sum(g.k_joint==0),correct_family=sum(g.selected==g.family),mismatch=sum(g.mismatch),median_span=g.span.median(),median_lower_span=g.lower_span.median(),correct_low_family=sum(g.low_family==g.family))
        for method in ['WW','fixed','lower','joint']:
            ae=abs(g['k_'+method]-k)
            x[method+'_MAE']=ae.mean() if x['family']!='smooth' else np.nan
            x[method+'_within2']=sum(ae<=2) if x['family']!='smooth' else np.nan
        for method in ['WW','MSD','lower','joint','bias_corrected']:
            x[method+'_alpha_MAE']=abs(g['alpha_'+method]-g.truth).mean()
        data.append(x)
    return pd.DataFrame(data)
def main():
    args=[(f,m,n,round(k*m/128),a,25) for f in SHAPES+['smooth'] for m,n in [(128,128),(300,784)] for k in [10,30,60] for a in [1.6,2.,2.75]]
    args.extend([('white',m,n,0,0,100) for m,n in [(128,128),(300,784)]])
    grid()
    with ProcessPoolExecutor(4) as pool:
        d=pd.concat(pool.map(run,args),ignore_index=True)
    d.to_csv(HERE/'trials.csv.gz',index=False)
    q=summarize(d,['family','M','N'])
    print(q.round(3).to_string(index=False))
    q.to_csv(HERE/'summary.csv',index=False)
    summarize(d,['family','M','N','planted']).to_csv(HERE/'by_size.csv',index=False)
if __name__=='__main__':main()
