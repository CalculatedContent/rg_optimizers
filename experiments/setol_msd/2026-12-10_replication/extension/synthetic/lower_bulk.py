"""Exploratory lower-bulk estimator on an independent second set of draws."""
from benchmark import *
def mp_cdf(x,c):
    q=np.sqrt(c)
    th=np.arccos(np.clip((1+c-x)/(2*q),-1.,1.))
    y=np.sin(th)/q+th*(1+c)/(2*c)
    if c<1:y-=(1-c)/c*np.arctan2((1+q)*np.sin(.5*th),(1-q)*np.cos(.5*th))
    return np.clip(y/np.pi,0,1)
def mp_onset(x,c):
    """Fit each ascending prefix after dividing by its own mean. Returns a rank and raw KS mismatch."""
    y=np.sort(x)
    m=len(y)
    i=np.arange(1,m+1)
    j=i[:,None]
    mu=y.cumsum()/i
    prob=mp_cdf(y[None,:]/mu[:,None],c)
    residual=np.maximum(prob-(i-1)/j,i/j-prob)
    D=np.where(i<=j,residual,0).max(axis=1)
    # prefer including more bulk in a tie
    idx=m-1-np.argmin(D[::-1])
    return m-idx-1,D[idx],D[-1]
def cases(z):
    M,N,a,k,f=z
    rng=np.random.default_rng([930478,M,N,int(a*100),k,['white','separated','smooth'].index(f)])
    rows=[];allx=[]
    for i in range(50):
        g=M-k if f=='separated' else M;n=round(g*N/M)
        G=rng.normal(size=(g,n))/np.sqrt(n)
        if f=='separated':
            bulk=np.linalg.eigvalsh(G@G.T)
            x=np.r_[bulk,1.1*bulk[-1]*rng.random(k)**(-1/(a-1))]
        else:
            if f=='smooth':G[:k]*=rng.random((k,1))**(-.5/(a-1))
            x=np.linalg.svd(G,compute_uv=False)**2
        y=np.sort(x)[::-1]
        rank,dist,d0=mp_onset(y,M/N)
        allx.append(y)
        rows.append(dict(M=M,N=N,family=f,truth=a,planted=k,rep=i,k_MP=rank,KS=dist,full_KS=d0))
    x=np.stack(allx)
    t=pd.DataFrame(rows)
    t['k_WW']=ww(x)['k_clip'] if M==128 else scan(x)[2]
    for name in ['WW','MP']:
        t['error_'+name]=np.nan if f=='smooth' else (t['k_'+name]-k).abs()
    return t
if __name__=='__main__':
    tasks=[(m,n,a,round(m*k/128),f) for m,n in [(128,128),(300,784)] for k in [10,30,60] for a in [1.6,2.,2.75] for f in ['separated','smooth']]
    tasks+=[(128,128,0,0,'white'),(300,784,0,0,'white')]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:d=pd.concat(pool.map(cases,tasks),ignore_index=True)
    d.to_csv(HERE/'lower_bulk_trials.csv.gz',index=False)
    d['rank_zero']=(d.k_MP==0)
    d['within2']=np.where(d.family=='smooth',np.nan,d.error_MP<=2)
    d['exact']=np.where(d.family=='smooth',np.nan,d.error_MP==0)
    def summary(keys):
        return d.groupby(keys).agg(draws=('KS','size'),WW_MAE=('error_WW','mean'),MP_MAE=('error_MP','mean'),rank_zero=('rank_zero','sum'),MP_within_2=('within2',lambda v:v.sum(min_count=1)),MP_exact=('exact',lambda v:v.sum(min_count=1)),median_KS=('KS','median'),median_full_KS=('full_KS','median'),mean_rank_MP=('k_MP','mean'))
    summary(['family','M','N','planted']).to_csv(HERE/'lower_bulk_by_size.csv')
    q=summary(['family','M','N']);q.loc['smooth',['MP_within_2','MP_exact']]=np.nan
    q.to_csv(HERE/'lower_bulk.csv');print(q.to_string())
