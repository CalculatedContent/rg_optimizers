"""Refine the full and tail AD criterion with dense population quadrature.
Fixed rank is a sensitivity test, not a prior enforced in the free estimator.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from silverstein_profile import discrepancy, cdf as standard_cdf
from weightwatcher import WW_silverstein as ss

def forward(y,a,p,points):
 f,ls,lr=p;ratio=np.exp(lr)
 if a=='two_atom':t=np.array([1.,ratio]);w=np.array([1-f,f])
 else:t=np.r_[1.,ratio*np.exp(ss._LOG_QUANTILES/(a-1))];w=np.r_[1-f,f*ss._MASSES]
 z,F,ok=ss._forward(t,w,1.,np,refine_bulk=True,bulk_points=points)
 return np.interp(y/np.exp(ls),z,F,left=0,right=1) if ok else None

def fit(job):
 x,ks,a,mode,p0,maxfev=job; n=len(x); y=x/np.median(x)
 if mode=='fixed27':p0=p0[1:]; fixed=27/n
 bounds=[(np.log(max(y[0]*.1,1e-8)),np.log(y[-1]*2)),(0,np.log(20.))]
 if mode!='fixed27':bounds=[(.001,.999) if mode=='free' else (10/n,1-10/n)]+bounds
 def expand(p):return np.r_[fixed,p] if mode=='fixed27' else p
 def objective(p):
  v=forward(y,a,expand(p),512);s=discrepancy(v,ks) if v is not None else None
  return s['joint_ad'] if s is not None else 1e6
 start=time.monotonic()
 p0=np.array([np.clip(t,l+1e-7,h-1e-7) for t,(l,h) in zip(p0,bounds)])
 opt=minimize(objective,p0,method='Powell',bounds=bounds,options=dict(maxfev=maxfev,ftol=1e-7,xtol=1e-4))
 p=expand(opt.x); v=forward(y,a,p,2048);s=discrepancy(v,ks) if v is not None else None
 return dict(alpha=a,mode=mode,success=bool(opt.success),evaluations=int(opt.nfev),elapsed=time.monotonic()-start,
             coarse_score=float(opt.fun),f=float(p[0]),k=int(round(n*p[0])),scale=float(np.exp(p[1])*np.median(x)),
             onset_ratio=float(np.exp(p[2])),**(s or dict(joint_ad=None)))
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--maxfev',type=int,default=180);p.add_argument('--input',required=True);p.add_argument('--profile',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 x=np.sort(np.linalg.svd(np.load(a.input)['K1'].astype(float),compute_uv=False)**2);m=np.median(x); ks=[19,27,28]
 rows=[json.loads(t) for t in open(a.profile)]
 alphas=[1.5,2.,2.5,3.,3.5,4.,4.5,5.,6.5,12.,20.,50.,'two_atom']
 jobs=[]
 for alpha in alphas:
  rr=[r for r in rows if r['alpha']==alpha and r.get('joint_ad') is not None]
  if not rr:continue
  r=min(rr,key=lambda z:z['joint_ad']); p0=[r['f'],np.log(r['scale']/m),np.log(r['onset_ratio'])]
  k=27;b=x[:-k].mean(); neutral=[k/len(x),np.log(b/m),np.log(x[-k]/b)]
  jobs.append((x,ks,alpha,'fixed27',neutral,a.maxfev))
  jobs.append((x,ks,alpha,'free',p0,a.maxfev))
  jobs.append((x,ks,alpha,'min10',neutral,a.maxfev))
 with open(a.output,'w') as f,ProcessPoolExecutor(a.workers) as pool:
  futures=[pool.submit(fit,j) for j in jobs]
  for q in as_completed(futures):
   try:r=q.result();f.write(json.dumps(r)+'\n');f.flush();print(r['alpha'],r['mode'],r['joint_ad'],r['k'],r['success'],flush=True)
   except Exception as e:print('ERROR',repr(e),flush=True)
if __name__=='__main__':main()
