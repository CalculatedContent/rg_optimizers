"""Tail-cutoff-informed multistart Silverstein profile (exploratory CPU study).
Slope-MP is not used. Compare all candidates on identical full and tail CDF points.
AD is a discrepancy, not an iid p-value for correlated matrix eigenvalues.
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from weightwatcher import WW_silverstein as ss

def ad_per_point(p):
    p=np.asarray(p,float); n=len(p)
    if n<2 or not np.isfinite(p).all():return np.inf
    q=np.clip(p,1e-12,1-1e-12)
    return max(0.,float(-1-np.dot(2*np.arange(n)+1,np.log(q)+np.log1p(-q[::-1]))/n**2))

def discrepancy(cf,ks):
    n=len(cf)
    g=np.arange(n)/n
    full_ks=float(max(np.max((g+1/n)-cf),np.max(cf-g)))
    full_ad=ad_per_point(cf)
    tails=[]
    for k in ks:
        p=cf[-k:]
        if 1-p[0]<=1e-12:return None
        q=(p[1:]-p[0])/(1-p[0]); h=len(q); u=(np.arange(h)+.5)/h
        tails.append(dict(k=int(k),strict_exceedances=h,ad=ad_per_point(q),
                          ks=float(np.max(abs(q-u))+.5/h),
                          log_survival_rmse=float(np.sqrt(np.mean((np.log(np.maximum(1-q,1e-12))-np.log(1-u))**2)))))
    tail_ad=float(np.mean([r['ad'] for r in tails]))
    return dict(full_ad=full_ad,mean_tail_ad=tail_ad,joint_ad=full_ad+tail_ad,
                full_ks=full_ks,tail_ks_mean=float(np.mean([r['ks'] for r in tails])),tail_windows=tails)

def cdf(y,alpha,p,dense):
    f,ls,lr=p; scale=np.exp(ls); ratio=np.exp(lr)
    if alpha=='two_atom':
        tau=np.array([1.,ratio]);w=np.array([1-f,f])
    elif alpha=='mp':
        tau=np.array([1.]);w=np.array([1.])
    elif dense:
        tau=np.r_[1.,ratio*np.exp(ss._LOG_QUANTILES/(alpha-1))]
        w=np.r_[1-f,f*ss._MASSES]
    else:
        u=(np.arange(40)+.5)/40
        tau=np.r_[1.,ratio*np.exp(-np.log1p(-u)/(alpha-1))];w=np.r_[1-f,np.full(40,f/40)]
    z,F,valid=ss._forward(tau,w,1.,np,refine_bulk=True,bulk_points=(2048 if dense else 512))
    if not valid:return None
    return np.interp(y/scale,z,F,left=0.,right=1.)

def fit(job):
    x,ks,alpha,start,label,metric,maxfev=job
    y=x/np.median(x)
    f,scale,ratio=start;p=np.array([f,np.log(scale/np.median(x)),np.log(ratio)])
    bounds=[(.001,.999),(np.log(max(y[0]*.1,1e-8)),np.log(y[-1]*2)),(0.,np.log(20.))]
    def fun(p):
        try:
            cf=cdf(y,alpha,p,False)
            d=discrepancy(cf,ks) if cf is not None else None
            return d[metric] if d else 1e6
        except (FloatingPointError,ValueError,OverflowError):return 1e6
    tic=time.monotonic()
    o=minimize(fun,p,method='Powell',bounds=bounds,
               options=dict(maxfev=maxfev,xtol=2e-4,ftol=2e-6))
    cf=cdf(y,alpha,o.x,True)
    d=discrepancy(cf,ks) if cf is not None else None
    return dict(alpha=alpha,start=label,optimization_metric=metric,success=bool(o.success),
                evaluations=int(o.nfev),coarse_score=float(o.fun),f=float(o.x[0]),
                k=int(round(o.x[0]*len(x))),scale=float(np.exp(o.x[1])*np.median(x)),
                onset_ratio=float(np.exp(o.x[2])),elapsed=time.monotonic()-tic,
                **(d or dict(joint_ad=None)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default='muon/kq_weights.npz')
    ap.add_argument('--matrix',default='K1');ap.add_argument('--output',required=True)
    ap.add_argument('--workers',type=int,default=5);ap.add_argument('--maxfev',type=int,default=240)
    ap.add_argument('--metrics',nargs='+',default=['joint_ad'])
    ap.add_argument('--grid',nargs='+',type=float,default=[1.5,1.75,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4,4.25,4.5,5,6,6.5,8,12,20,50])
    ap.add_argument('--windows',nargs='+',type=int,default=[19,27,28])
    args=ap.parse_args()
    w=np.load(args.input)[args.matrix].astype(float)
    x=np.sort(np.linalg.svd(w,compute_uv=False)**2);n=len(x)
    ks=sorted(set(args.windows)); assert all(3<=k<n for k in ks)
    k=ks[len(ks)//2]; scale=x[:-k].mean();ratio=x[-k]/scale
    starts=[('cutoff', (k/n,scale,max(1.,ratio))),
            ('low',(0.05,x[:int(.95*n)].mean(),1.5)),
            ('high',(.85,x[:max(1,int(.15*n))].mean(),min(20.,max(1.,x[int(.15*n)]/x[:int(.15*n)].mean()))))]
    jobs=[(x,ks,a,p,name,m,args.maxfev) for m in args.metrics for a in args.grid+['two_atom','mp'] for name,p in starts]
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f,ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(fit,j) for j in jobs]
        for q in as_completed(futures):
            try:r=q.result();f.write(json.dumps(dict(matrix=args.matrix,**r))+'\n');f.flush();print(args.matrix,r['alpha'],r['start'],r['joint_ad'],r['k'],flush=True)
            except Exception as exc:print('FIT ERROR',repr(exc),flush=True)
if __name__=='__main__':main()
