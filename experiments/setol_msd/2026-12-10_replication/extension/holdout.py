"""Independent draws with new ranks and exponents. Do not tune thresholds here."""
from transfer import *
from msd_diagnostic import body
from scan import scan
from concurrent.futures import ProcessPoolExecutor
def trial(job):
    rep,m,n=job
    rng=np.random.default_rng([5681270,rep,m,n]);rows=[];X=[]
    for i in range(40):
        k=int(rng.integers(round(.1*m),round(.48*m)))
        a=float(rng.choice([1.45,1.85,2.,2.35,3.25]));b=m-k
        kind=['sharp','smooth','white','lognormal'][i%4]
        if kind=='sharp':
            mech=int(rng.integers(3))
            g=m if mech==2 else b
            nn=round(n*g/m) if mech==0 else n
            G=rng.normal(size=(g,nn))/np.sqrt(nn)
            x=np.linalg.eigvalsh(G@G.T)[:b]
            x=np.r_[x,x[-1]*rng.random(k)**(-1/(a-1))]
        else:
            G=rng.normal(size=(m,n))/np.sqrt(n)
            if kind=='smooth':G[:k]*=rng.random((k,1))**(-.5/(a-1))
            if kind=='lognormal':G*=np.exp(rng.normal(scale=.75,size=(m,1)))
            x=np.linalg.svd(G,compute_uv=False)**2
        x=np.sort(x)[::-1]
        X.append(x);d=body(x,n)
        rows.append(dict(rep=rep,i=i,M=m,N=n,family=kind,k=k if kind=='sharp' else np.nan,
            truth=a if kind in ['sharp','smooth'] else np.nan,**d))
    X=np.stack(X);z=pd.DataFrame(rows)
    if m==128:
        a=ww(X);z['ww']=a['clip'];z['kww']=a['k_clip']
    else:z['ww'],_,z['kww']=scan(X)
    scale=msd.fit_spectra(X,m/n)[:,2]
    z['alpha4']=[msd.multiscale(x,m/n,.05/s)[-1,-1] for x,s in zip(X,scale)]
    z['hybrid']=np.where(z.status=='white-compatible',np.nan,np.where(z.status=='sharp-candidate',z.lower_alpha,z.alpha4))
    return z
if __name__=='__main__':
    msd.grid()
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        t=pd.concat(pool.map(trial,[(r,m,n) for m,n in [(128,128),(300,784)] for r in range(20)]))
    t.to_csv(BASE/'holdout.csv.gz',index=False)
    out=[]
    for (fam,m),g in t.groupby(['family','M']):
        h=g[g.status=='sharp-candidate'];z=g.dropna(subset=['hybrid'])
        out.append(dict(family=fam,M=m,N=len(g),white=sum(g.status=='white-compatible'),accepted=len(h),
            near_filtered=sum((g.alpha4-2).abs()<=.1),ww_mae=(z.ww-z.truth).abs().mean(),filter_mae=(z.alpha4-z.truth).abs().mean(),
            hybrid_mae=(z.hybrid-z.truth).abs().mean(),rank_ww=(h.kww-h.k).abs().mean(),rank_hybrid=(h['rank']-h.k).abs().mean()))
    print(pd.DataFrame(out).round(5).to_string(index=False))
    pd.DataFrame(out).to_csv(BASE/'holdout.csv',index=False)
