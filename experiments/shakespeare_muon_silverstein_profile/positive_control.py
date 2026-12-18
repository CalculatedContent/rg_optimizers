"""Deterministic Silverstein quantiles positive control (not a finite-sample p-value)."""
import json,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from silverstein_profile import fit
from weightwatcher import WW_silverstein as ss
if __name__=='__main__':
 alpha=2.5;n=128;fraction=.25;ratio=6.
 t=np.r_[1.,ratio*np.exp(ss._LOG_QUANTILES/(alpha-1))]
 w=np.r_[1-fraction,fraction*ss._MASSES]
 z,F,ok=ss._forward(t,w,1.,np,refine_bulk=True,bulk_points=4096);assert ok
 x=np.interp((np.arange(n)+.5)/n,F,z)
 ks=[26,32,38];k=32;s=x[:-k].mean();r=x[-k]/s
 starts=[('truth',(fraction,1,ratio)),('reference',(k/n,s,max(1,r)))]
 jobs=[(x,ks,a,p,l,'joint_ad',350) for a in [1.5,2,2.5,3,3.5,4.5,6.5,12,'two_atom'] for l,p in starts]
 with ProcessPoolExecutor(4) as pool,open('positive_control.jsonl','w') as f:
  for fut in as_completed([pool.submit(fit,j) for j in jobs]):
   try:
    r=fut.result();print(r['alpha'],r['start'],r['joint_ad'],r['k'],flush=True);f.write(json.dumps(r)+'\n');f.flush()
   except Exception as e:print('error',repr(e),flush=True)
