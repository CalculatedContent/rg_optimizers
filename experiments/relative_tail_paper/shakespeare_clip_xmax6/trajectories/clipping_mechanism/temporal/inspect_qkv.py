"""Read the 31 recovered spectra and reproduce the branch scores and 21k deletion/cutoff check."""
import argparse
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def fit_tail(tail):
    if len(tail)<2 or np.any(tail<=0):
        raise ValueError("Expected at least two positive ordered eigenvalues.")
    ratio=tail/tail[0]; n=len(tail)
    alpha=1+n/np.log(ratio).sum()
    D=np.max(np.abs(1-ratio**(1-alpha)-np.arange(n)/n))
    return alpha,D


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spectra",type=Path,default=HERE/"qkv_spectra_50.npz")
    p.add_argument("--output",type=Path,default=HERE/"qkv_cutoff_by_removal_21000.csv")
    a=p.parse_args()
    import csv
    with np.load(a.spectra) as pack:
        assert sorted(map(int,pack.files))==list(range(20000,21501,50))
        wins=[]
        for step in range(20000,21501,50):
            full=pack[str(step)]
            assert np.all(np.diff(full)>=0) and np.all(full>0.00001) and len(full)==128
            candidates=[(fit_tail(full[-k:])[1],k) for k in range(2,len(full)+1)]
            wins.append(min(candidates)[1])
            if step%500==0: print(step,"best k",wins[-1],"D19 minus D124",fit_tail(full[-19:])[1]-fit_tail(full[-124:])[1])
        print("Switches in 30 intervals:",np.count_nonzero(np.diff(wins)))
        rows=[]
        for removed in (0,2):
            full=pack["21000"]
            retained=full[:len(full)-removed]
            for name,k in [("narrow",19),("broad",124)]:
                tail=retained[len(full)-k:]
                alpha,D=fit_tail(tail)
                rows.append(dict(step=21000,lower_cutoff=name,k_if_full=k,removed=removed,k_retained=len(tail),
                                 xmin=tail[0],alpha=alpha,D=D))
    with a.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    print("Four controlled fits:",[(r['lower_cutoff'],r['removed'],round(r['alpha'],5),round(r['D'],6)) for r in rows])


if __name__=="__main__":main()
