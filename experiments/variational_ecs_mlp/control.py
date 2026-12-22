"""Independent check for alignment induced by the sector-exchange initialization."""
from sweep import Sweep, RANKS, REPS, save
from pathlib import Path
import numpy as np
import sys

def natural(s, j, r, method, solutions):
    q=np.stack([a[2][j] for a in solutions]).astype(float)
    d=(q@q.transpose(0,2,1)).mean(axis=0)
    n,phi=np.linalg.eigh(d)
    centers=(phi**2).T@s.spec[j]
    assert np.isclose(n.sum(),r,atol=1e-4)
    assert np.isclose(n@centers,np.diag(d)@s.spec[j])
    return [dict(**s.common, rank=r, method=method, index=i+1, occupation=x, rayleigh=val)
            for i,(x,val) in enumerate(zip(n[::-1],centers[::-1]))]

s=Sweep(Path("verified"),sys.argv[1])
j=s.first
rows=[]
for r in RANKS:
    for blocked in (False,True):
        # Pure top-r start. In the unrestricted arm the Slope-MP fit cannot
        # alter the objective, the start, any gradient, or step selection.
        sols=[(*s.optimize(r,rep,blocked,False),None) for rep in range(REPS)]
        method="block" if blocked else "rotate"
        s.record(r,method,sols)
        rows+=natural(s,j,r,method,sols)
    print("Completed rank",r,flush=True)
folder=Path("results")
folder.mkdir(exist_ok=True)
for name,data in [("ranks",s.ranks),("occupations",s.occ),("natural",rows),("replicates",s.detail)]:
    save(folder,name,data)
