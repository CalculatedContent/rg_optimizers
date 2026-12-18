"""Use identical candidates for K1 under alternative *scoring* windows."""
import json
from pathlib import Path
import numpy as np
from search import MODELS,RULES,OFFSETS,scores,save
sets=[(13,),(12,24,36),(13,26,39),(14,28,42),(18,26,27)]
x=np.array(json.loads(Path('spectra.json').read_text())['K1'])
def work(i):
    z,F=np.load(f'bank/{i}.npy')
    s=np.median(x)/np.interp(.5,F,z)*np.exp(OFFSETS)
    p=np.interp(x/s[:,None],z,F,left=0.,right=1.)
    losses=np.array([scores(p,windows=h) for h in sets])
    return losses.min(axis=1),s[losses.argmin(axis=1)]
if __name__=='__main__':
    result=list(map(work,range(len(MODELS))))
    val,scale=map(np.array,zip(*result))
    A,K,R=np.array(MODELS).T
    rows=[]
    for j,h in enumerate(sets):
        for d,rule in enumerate(RULES):
            for label,mask in [('Pareto',A>1),('Pareto_k2',(A>1)&(K>=2)),('no_Pareto',A<=0)]:
                i=np.argmin(np.where(mask,val[:,j,d],np.inf))
                rows.append(dict(windows='/'.join(map(str,h)),rule=rule,candidates=label,
                                 family='Pareto' if A[i]>1 else 'MP' if A[i]<0 else 'two_atom',
                                 alpha=A[i] if A[i]>1 else '',k=int(K[i]),scale=scale[i,j,d],
                                 ratio=R[i],loss=val[i,j,d]))
    save('K1_windows.csv',rows)
