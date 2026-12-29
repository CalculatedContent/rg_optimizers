"""Stress test with iid Pareto population eigenvalues instead of midpoint quantiles."""
import numpy as np
import search
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys

def draw(rng,truth):
    alpha,k,r=truth
    tau=np.ones(search.N)
    tau[-k:]=r*(1.+rng.pareto(alpha-1,size=k))
    w=rng.standard_normal((search.N,search.N))*np.sqrt(tau/search.N)
    return np.linalg.eigvalsh(w@w.T)

def run(workers):
    rng=np.random.default_rng(934203)
    data={f'{key}:{i}':(draw(rng,t),draw(rng,t)) for key,t in search.TRUTHS.items() if t[0]>1 for i in range(search.REPS)}
    x=np.array([pair[0] for pair in data.values()])
    with ProcessPoolExecutor(workers,initializer=search.setup,initargs=(x,)) as pool:
        res=list(pool.map(search.search_one,range(len(search.MODELS)),chunksize=8))
    vals,ix,anchors=map(np.array,zip(*res))
    A=np.array(search.MODELS)[:,0]
    rows=[]
    for j,(name,(train,test)) in enumerate(data.items()):
        a,k,r=search.TRUTHS[name.split(':')[0]]
        for d,rule in enumerate(search.RULES):
            loss=vals[:,j,d]
            i=np.argmin(np.where(A>1,loss,np.inf))
            near=loss[A<=1].min()
            b,h,q=search.MODELS[i]
            s=anchors[i,j]*np.exp(search.OFFSETS[ix[i,j,d]])
            z,F=np.load(f'bank/{i}.npy')
            def score(y):
                return search.scores(np.interp(y/s,z,F,left=0.,right=1.))
            assert np.isclose(score(train)[d],loss[i])
            v=score(test)
            rows.append(dict(matrix=name,rule=rule,alpha=b,k=h,pop_onset=s*q,truth_alpha=a,truth_k=k,
                             truth_onset=r,alpha_AE=abs(b-a),k_AE=abs(h-k),onset_AE_pct=100*abs(s*q/r-1),
                             pareto_wins=loss[i]<near,test_KS=v[0],test_tailKS=v[2]))
    search.save('random_tail.csv',rows)
if __name__=='__main__':run(int(sys.argv[1]))
