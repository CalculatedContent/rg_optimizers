"""Describe all unclipped candidate cutoffs without choosing one from validation."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    rows=[]
    for p in sorted(ROOT.glob('seed_*/esd.csv.gz')):
        d=pd.read_csv(p)
        z=pd.read_csv(p.parent/'ranks.csv').set_index('name')
        for name,sub in d.groupby('name'):
            x=sub.eigenvalue.to_numpy()
            r=z.loc[name]
            for k in range(2,int(np.sum(x>1.e-5))+1):
                lx=np.log(x[:k]/x[k-1])
                a=1+1/lx.mean()
                ks=lambda b: np.max(abs(np.exp((1-b)*lx)-np.arange(1,k+1)/k))
                rows.append(dict(seed=int(r.seed),name=name,k=k,alpha_mle=a,ks_mle=ks(a),ks_fixed=ks(r.a4),signed_gap=r.k_erg-k))
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'cutoff_profiles.csv.gz',index=False)
    print(out.query('seed==1342 and name=="K1"').nsmallest(5,'ks_mle').to_string(index=False))
if __name__=='__main__':main()

