"""Verify the entire reduced Muon K1 grid across all 25 scales independently in NumPy."""
import numpy as np
from pathlib import Path
import study
import run,panel
import csv

def independent(x,z,F):
    scales=np.median(x)/np.interp(.5,F,z)*np.exp(panel.OFF)
    n=len(x)
    p=np.clip(np.interp(x[None,:]/scales[:,None],z,F,left=0,right=1),1e-12,1-1e-12)
    base=-1.-np.sum((2*np.arange(n)+1)*(np.log(p)+np.log1p(-p[:,::-1])),axis=1)/n**2
    out=[base]
    for width in [.5,1.,2.]:
        edges=[np.median(x)]
        while edges[-1]<x[-1]:
            edges.append(edges[0]*2**(width*len(edges)))
        masses=np.interp(np.array(edges)[None,:]/scales[:,None],z,F,left=0,right=1)
        residual=[]
        for j,(lo,hi) in enumerate(zip(edges,[*edges[1:],np.inf])):
            empirical=np.count_nonzero((x>lo)&(x<=hi))
            expected=n*((1. if np.isinf(hi) else masses[:,j+1])-masses[:,j])
            residual.append(4*(np.sqrt(empirical+.375)-np.sqrt(expected+.375))**2/n)
        out.append(base+np.mean(residual,axis=0))
    return np.column_stack(out)

def main():
    name='K1'
    x=run.inputs('square')[name]
    folder=panel.directory(1.)
    study.prepare({name:x,'scaled':8*x},folder)
    maximum=0.
    for i in panel.IDS:
        z,F=np.load(Path(folder)/f'{i}.npy')
        scores=independent(x,z,F)
        loss,chosen=study.score(i)
        np.testing.assert_allclose(loss[0],scores.min(axis=0),rtol=1e-7,atol=2e-10)
        np.testing.assert_allclose(loss[0],scores[chosen[0],np.arange(4)],rtol=1e-7,atol=2e-10)
        np.testing.assert_allclose(loss[0],loss[1],rtol=1e-7,atol=2e-10)
        maximum=max(maximum,np.max(np.abs(loss[0]-scores.min(axis=0))))
    row=dict(label=name,shapes=len(panel.IDS),scales=len(panel.OFF),objectives=4,max_abs_error=maximum)
    print(row)
    with (study.HERE/'check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=row)
        w.writeheader()
        w.writerow(row)
if __name__=='__main__':main()
