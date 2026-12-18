"""Run using the pinned WeightWatcher and bench.py from the associated benchmark."""
import numpy as np, pandas as pd, bench as b
from concurrent.futures import ProcessPoolExecutor
from itertools import product
def draw(case):
 m,q,rep=case
 n=round(m*q)
 rng=np.random.default_rng(879103+m*10000+int(q*100)*10+rep)
 a=1.5+2.5*(rep+rng.random())/8
 U=b.frame(m,m,rng);V=b.frame(n,m,rng)
 bulk=b.spectrum(rng.normal(size=(m,n))/np.sqrt(n))
 u=rng.random(m)
 rows=[]
 for family in ('dense','mixed','iid_dense','iid_mixed'):
  k=round(.2*m) if 'mixed' in family else m
  tail=np.sort(u[:k]**(-1/(a-1))) if 'iid' in family else b.quantiles(k,a)
  x=np.r_[bulk[:-k],tail*bulk[-k-1]] if k<m else tail
  x=x*m/x.sum()
  w=(U*np.sqrt(x))@V.T
  metrics=b.randomized(w,x,6,b.seed_for('lut',m,n,rep))
  rows.append(dict(id=f'{family}/{m}/{n}/{rep}',family=family,m=m,n=n,q=n/m,target=a,rep=rep,**metrics,**b.estimates(x,m,n)))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:
  rows=[r for block in pool.map(draw,product([64,100,128,200,256],[1,1.75,3,4,7],range(8))) for r in block]
 pd.DataFrame(rows).to_csv('out/challenge.csv',index=False)
