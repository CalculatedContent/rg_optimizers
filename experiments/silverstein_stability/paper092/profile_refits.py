"""Benchmark the exact eight-start CDF solver on replayed Wiki103 paired draws."""
from pathlib import Path
import argparse
import csv
import sys
import time
import types

import numpy as np

if __package__:
    from . import fast_ww
else:
    import fast_ww


def load_ww(dirname):
    module = types.ModuleType("pinnedww")
    module.__path__ = [str(Path(dirname).resolve())]
    sys.modules[module.__name__] = module
    from pinnedww import WW_silverstein
    return WW_silverstein


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def examples(data, count):
    obs = {r['matrix']:r for r in rows(data/'layers.csv') if r['method']=='Thamm_MLE'}
    vals = np.load(data/'spectra.npz', allow_pickle=False)
    for item in rows(data/'bootstrap_plan.csv'):
        if 'Silverstein' not in item['active']: continue
        name = item['matrix']
        v = np.sort(vals[name])
        row = obs[name]
        xmin, alpha = float(row['test_cutoff']),float(row['alpha'])
        bulk = v[v<xmin]
        rng = np.random.RandomState(int(item['seed']))
        for rep in range(count):
            nb = int((rng.random_sample(len(v)) < len(bulk)/len(v)).sum())
            rnd = rng.random_sample(len(v)-nb).clip(min=1e-300)
            x = np.sort(np.r_[xmin*rnd**(1/(1-alpha)),rng.choice(bulk, size=nb)])
            yield name, rep, x, (int(row['rows']),int(row['cols']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ww',type=Path)
    ap.add_argument('data',type=Path)
    ap.add_argument('--draws',type=int,default=1)
    ap.add_argument('--limit',type=int,default=100000)
    ap.add_argument('--compare',type=int,default=1)
    args=ap.parse_args()
    ww=load_ww(args.ww)
    fast=fast_ww.bind(ww)
    times=[]
    for j,(name,rep,x,shape) in enumerate(examples(args.data,args.draws)):
        if j>=args.limit: break
        opts=dict(alpha_init='multistart',objective='cdf')
        t=time.process_time()
        result=fast(x,shape,**opts)
        dt=time.process_time()-t
        times.append(dt)
        print(name,rep,'shape',shape,'alpha',result['alpha'],'k',result['k'],
              'n_valid',result['n_valid_starts'],'cpu_s',round(dt,4),flush=True)
        if j<args.compare:
            t=time.process_time()
            reference=ww.fit_silverstein(x,shape,**opts)
            base=time.process_time()-t
            assert set(reference)==set(result)
            for key in reference:
                np.testing.assert_array_equal(result[key],reference[key],err_msg=key)
            print("Identical reference",name,rep,round(base,4),'s, speedup',round(base/dt,2),flush=True)
    print(len(times),"refits. Median, mean, p95 seconds:",np.median(times),np.mean(times),np.quantile(times,.95),
          "Projected CPU hours per 250000 draws:",np.mean(times)*250000/3600)
