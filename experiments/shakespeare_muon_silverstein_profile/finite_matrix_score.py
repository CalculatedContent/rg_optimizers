"""Finite-Wishart energy score using paired Monte Carlo draws.
This measures predictive fit of the entire correlated ordered spectrum.
It is not a calibrated goodness-of-fit p-value and assumes Gaussian Wishart.
"""
import numpy as np,json,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed

def cov_eigs(a,f,s,r,n):
    if a=='mp':return np.full(n,s)
    k=min(n,max(0,int(round(f*n))))
    if k==0:return np.full(n,s)
    if a=='two_atom':tail=np.full(k,s*r)
    else:tail=s*r*np.exp(-np.log1p(-(np.arange(k)+.5)/k)/(float(a)-1))
    return np.r_[np.full(n-k,s),tail]

def simulate(job):
    name,a,f,s,r,obs,B=job
    n=len(obs);tau=cov_eigs(a,f,s,r,n);med=np.median(obs)
    def feature(ev):
        v=np.log1p(ev/med)
        return np.r_[v/np.sqrt(n),v[-27:]/np.sqrt(27)]
    target=feature(obs)
    rng=np.random.default_rng(93417);scores=[];rm=[]
    for i in range(B):
        A=rng.standard_normal((n,n))*np.sqrt(tau/n)[None,:]
        C=rng.standard_normal((n,n))*np.sqrt(tau/n)[None,:]
        v=feature(np.linalg.eigvalsh(A@A.T).clip(0))
        w=feature(np.linalg.eigvalsh(C@C.T).clip(0))
        scores.append(.5*(np.linalg.norm(v-target)+np.linalg.norm(w-target)-np.linalg.norm(v-w)))
        rm.append(.5*(np.linalg.norm(v-target)+np.linalg.norm(w-target)))
    return dict(label=name,alpha=a,fraction=f,k=round(f*n),scale=s,onset_ratio=r,
                draws=B,mean=float(np.mean(scores)),se=float(np.std(scores,ddof=1)/np.sqrt(B)),
                distances=float(np.mean(rm)),replicates=scores)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--refined',required=True);ap.add_argument('--output',required=True);ap.add_argument('--draws',type=int,default=256);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    x=np.sort(np.linalg.svd(np.load(a.input)['K1'].astype(float),compute_uv=False)**2)
    rows=[json.loads(l) for l in open(a.refined)]
    cases=[]
    for alpha in (1.5,2.,2.5,3.,3.5,4.,4.5,6.5,12.,20.,50.,'two_atom'):
        for mode in ('free','fixed27'):
            rr=[r for r in rows if r['alpha']==alpha and r['mode']==mode and r.get('joint_ad') is not None]
            if not rr:continue
            r=rr[0];cases.append((f'{alpha}-{mode}',alpha,r['f'],r['scale'],r['onset_ratio'],x,a.draws))
    # Frozen parameters from the earlier L1-K replay: RG Actions run 50158520961.
    cases.extend([
      ('historical-two-atom','two_atom',.9417084954500097,.4152428382729158,8.304856765458315/.4152428382729158,x,a.draws),
      ('MP','mp',0,7.739799199804505,1.,x,a.draws),
      ('historical-AA',1.96215734109674,.04673300788626466,7.434200635649625,1.0883100902954372,x,a.draws),
      ('historical-BB',6.499999992552978,.9520268646287084,.38138829875579827,17.851582157797225,x,a.draws)])
    with ProcessPoolExecutor(a.workers) as pool,open(a.output,'w') as out:
        for q in as_completed([pool.submit(simulate,j) for j in cases]):
            r=q.result();out.write(json.dumps(r)+'\n');out.flush();print(r['label'],r['mean'],r['se'],r['k'],flush=True)
