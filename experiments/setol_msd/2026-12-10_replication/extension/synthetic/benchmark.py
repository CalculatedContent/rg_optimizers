"""Paired synthetic upper-rank experiment. Use Python 3.12 on Linux."""
import os,sys
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent.parent))
sys.path.insert(0,str(HERE.parent.parent/'mnist'))
from weightwatcher_msd import grid,fit_spectra,multiscale
from scan import ww,scan
METHODS=['WW','min20','half','full','exact']
SEED=1703061107

def scan_all(X,j):
    # X already excludes j upper modes dropped by WW. n includes the threshold.
    m,L=X.shape
    ii=np.arange(1,L+1)
    score=np.full((m,len(METHODS)),np.inf)
    ranks=np.zeros_like(score,dtype=int);alphas=score.copy()
    counts=np.sum(X>1e-5,axis=1)
    y=np.log(X);cum=y.cumsum(axis=1)
    for n in range(counts.max(),1,-1):
        t=y[:,n-1];b=n/(cum[:,n-1]-n*t)
        diff=np.exp(-b[:,None]*(y[:,:n]-t[:,None]))-ii[None,:n]/n
        a=-diff.min(axis=1);z=diff.max(axis=1)
        D=np.maximum(a,z)
        R=np.column_stack([D,D if n+j>=20 else np.full(m,np.inf),D+.5/n,D+1/n,np.maximum(a,z+1/n)])
        ok=(counts[:,None]>=n)&(R<score)
        score=np.where(ok,R,score)
        ranks=np.where(ok,n+j,ranks);alphas=np.where(ok,1+b[:,None],alphas)
    assert np.all(ranks>=2)
    return ranks,alphas

def run(config):
    family,M,N,k,a,part=config
    state=[SEED,int(family=='smooth'),M,N,k,round(a*100),part]
    rng=np.random.default_rng(state)
    X=[]
    for _ in range(25):
        pareto=rng.random(k)**(-1/(a-1))
        if family=='separated':
            B=M-k
            C=round(B*N/M)
            G=rng.normal(size=(B,C))/np.sqrt(C)
            bulk=np.linalg.eigvalsh(G@G.T)
            x=np.r_[bulk,1.1*bulk[-1]*pareto]
        else:
            G=rng.normal(size=(M,N))/np.sqrt(N)
            G[:k]*=np.sqrt(pareto)[:,None]
            x=np.linalg.svd(G,compute_uv=False)**2
        if x.min()<=0:raise ArithmeticError('nonpositive eigenvalue')
        X.append(np.sort(x)[::-1])
    X=np.stack(X)
    if M==128:
        w=ww(X);clip=w['dropped'];kref=w['k_clip'];aref=w['clip']
    else:
        aref,_,kref=scan(X);clip=np.zeros(len(X),int)
    rr=np.zeros((len(X),len(METHODS)),int);aa=np.zeros_like(rr,float)
    for j in np.unique(clip):
        mask=clip==j
        rr[mask],aa[mask]=scan_all(X[mask,j:],j)
    np.testing.assert_array_equal(rr[:,0],kref);np.testing.assert_allclose(aa[:,0],aref,rtol=1e-10)
    assert (rr[:,2]>=rr[:,0]).all() and (rr[:,3]>=rr[:,2]).all()
    scales=fit_spectra(X,M/N)[:,2]
    rows=[]
    for i,x in enumerate(X):
        a4=multiscale(x,M/N,.05/scales[i])[-1,-1]
        row=dict(family=family,M=M,N=N,planted=k,truth=a,rep=part*25+i,clipped=clip[i],alpha_MSD=a4)
        for h,name in enumerate(METHODS):
            row['k_'+name]=rr[i,h];row['alpha_'+name]=aa[i,h]
        rows.append(row)
    return pd.DataFrame(rows)
def stats(df,groups):
    rows=[]
    for key,x in df.groupby(groups):
        base=x.k_WW
        for name in METHODS+['MSD']:
            ae=(x['alpha_'+name]-x.truth).abs()
            ad=ae-(x.alpha_WW-x.truth).abs()
            r=dict(**dict(zip(groups,key)),rule=name,draws=len(x),valid=ae.count(),alpha_mae=ae.mean(),alpha_bias=(x['alpha_'+name]-x.truth).mean(),alpha_gain=-ad.mean(),alpha_gain_mcse=ad.sem())
            if name!='MSD':
                k=x['k_'+name]
                r.update(mean_rank=k.mean(),median_rank=k.median(),changes=(k!=base).sum(),mean_delta_k=(k-base).mean())
                if x.family.iloc[0]=='separated':
                    err=(k-x.planted).abs()
                    imp=(base-x.planted).abs()-err
                    r.update(rank_mae=err.mean(),rank_bias=(k-x.planted).mean(),rank_gain=imp.mean(),rank_gain_mcse=imp.sem(),exact=(err==0).sum(),within2=(err<=2).sum(),too_short=(k<x.planted).sum(),too_long=(k>x.planted).sum())
            rows.append(r)
    return pd.DataFrame(rows)
def main():
    tasks=[(family,M,N,round(kt*M/128),a,part)
        for family in ['separated','smooth'] for M,N in [(128,128),(300,784)] for kt in (10,30,60) for a in (1.6,2.,2.75) for part in range(4)]
    grid()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        df=pd.concat(pool.map(run,tasks),ignore_index=True)
    assert len(df)==3600
    df.to_csv(HERE/'trials.csv.gz',index=False)
    for filename,groups in [('cells',['family','M','N','planted','truth']),('by_size',['family','M','N','planted']),('by_alpha',['family','truth']),('summary',['family','M','N'])]:
        t=stats(df,groups)
        t.to_csv(HERE/(filename+'.csv'),index=False)
        if filename=='summary':print(t.round(4).to_string(index=False))
    print(df.groupby('family').alpha_MSD.count())
if __name__=='__main__':main()
