"""Construct missing 0.9.3 forward CDFs and compare native vs NumPy on each aspect."""
import sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from panel import IDS,directory
from accelerate import solve,cpu
HERE=Path(__file__).resolve().parent
def where(n):
    c=128/n
    ref=Path(directory(c))
    if all((ref/f'{i}.npy').exists() for i in IDS):return ref
    return HERE/f'bank-{n}'
def generate(args):
    n,i,check,folder=args
    c=128/n
    path=folder/f'{i}.npy'
    if not path.exists() or check:
        fast=solve(c,i,cpu)
        if check:
            ref=solve(c,i,None)
            assert np.array_equal(ref,fast),(c,i,np.max(np.abs(ref-fast)))
            if path.exists():assert np.array_equal(ref,np.load(path))
        if not path.exists():np.save(path,fast)
def build(n,workers):
    d=where(n)
    d.mkdir(exist_ok=True)
    checks=set(IDS[[0,60,245,-2,-1]])
    work=[(n,i,i in checks,d) for i in IDS if i in checks or not (d/f'{i}.npy').exists()]
    begin=time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for j,_ in enumerate(pool.map(generate,work,chunksize=2)):
            if (j+1)%100==0:print(n,j+1,time.monotonic()-begin,flush=True)
    print('Verified',n,len(work),time.monotonic()-begin,flush=True)
if __name__=='__main__':
    for n in map(int,sys.argv[2:]):build(n,int(sys.argv[1]))
