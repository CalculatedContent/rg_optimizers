"""Entrywise WeightWatcher randomization, with a paired shuffle noise floor."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh, qr
import weightwatcher
from weightwatcher.WW_sharp_mp import fit_sharp_mp
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.RMT_Util import jensen_shannon_distance as js

ALPHAS = (1.5, 1.75, 2., 2.25, 2.5, 3., 3.5, 4.)
ASPECTS = (1., 1.25, 1.5, 2., 3., 4., 5., 8., 10.)
SIZES = (60, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6000)
SALT = 'rd-v1'

def seed_for(*fields):
    data = json.dumps([SALT, *fields], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little')

def design(profile):
    """Each task owns a whole cell, including all independent random frames."""
    small = profile == 'pilot'
    for m in ((60,128,256) if small else SIZES):
        for q in ((1.,2.,4.,10.) if small else ASPECTS):
            n = round(m*q)
            if n > 6000:
                continue
            reps, shuffles = ((3,4) if small else (12,6) if m<=256 else
                              (6,4) if m<=512 else (3,4) if m<=1024 else
                              (2,3) if m<=2048 else (1,2))
            targets = ((1.5,2.,2.5,3.,4.) if small else ALPHAS if m<=1024 else
                       (1.5,2.,2.5,3.,4.) if m<=2048 else (1.5,2.,3.))
            for a in targets:
                yield (m,n,a,'paired',reps,shuffles)
                if m in (60,128,256,512,1024) and q in (1.,2.,4.,10.):
                    yield (m,n,a,'mixture',reps,shuffles)
            for family in ('gaussian','student'):
                yield (m,n,None,family,reps,shuffles)

def slices(profile, count):
    def cost(row):
        m,n,a,kind,r,s = row
        pairs = 2 if kind=='paired' else 1
        return r * (pairs*(s+1)+2) * m*m*n / 1e9 + (1 if kind=='paired' else r)*0.08
    loads = [0.]*count
    bins = [[] for _ in range(count)]
    for row in sorted(design(profile), key=cost, reverse=True):
        i = loads.index(min(loads))
        bins[i].append(row)
        loads[i] += cost(row)
    return bins

def cases(task):
    m,n,a,kind,reps,shuffles = task
    for r in range(reps):
        for family in (('pareto','localized') if kind=='paired' else (kind,)):
            yield (m,n,a,family,r,shuffles)

def case_id(m,n,a,family,r,s):
    return f'{family}-{m}x{n}-a{a}-r{r}'

def spectrum(w):
    w = w if w.shape[0] <= w.shape[1] else w.T
    ev = eigvalsh(w @ w.T, overwrite_a=True, check_finite=False, driver='evd')
    if ev[-1] <= 0 or ev[0] < -1e-10*ev[-1] or not np.isfinite(ev).all():
        raise ValueError('Invalid Gram spectrum')
    return np.maximum(ev, 0.)

def quantiles(m,a):
    # Ordered midpoint quantiles for the density p(lambda) proportional to lambda^-a.
    u = (np.arange(m,0,-1,dtype=float)-.5)/m
    return u ** (-1/(a-1))

def frame(n,m,rng):
    q,r = qr(rng.normal(size=(n,m)),mode='economic',overwrite_a=True,check_finite=False)
    q *= np.where(np.diag(r)<0.,-1.,1.)
    return q

def make_matrix(m,n,a,family,r):
    rng = np.random.default_rng(seed_for('matrix',m,n,family,r))
    if family == 'gaussian':
        return rng.normal(size=(m,n))/np.sqrt(n), None
    if family == 'student':
        return rng.standard_t(2.5,size=(m,n))/np.sqrt(5*n), None
    if family == 'mixture':
        k = round(.2*m)
        ev = spectrum(rng.normal(size=(m,n))/np.sqrt(n))
        ev[-k:] = ev[-k-1]*quantiles(k,a)
    else:
        ev = quantiles(m,a)
    ev = ev*(m/ev.sum())
    if family == 'localized':
        w = np.zeros((m,n))
        w[np.arange(m),np.arange(m)] = np.sqrt(ev)*rng.choice([-1,1],size=m)
    else:
        w = (frame(m,m,rng)*np.sqrt(ev)) @ frame(n,m,rng).T
    return w, ev

def estimates(ev,m,n):
    fit = dict(alpha=None,ok=0,k=None,onset=None,slope_status='failed',
               alpha_mle=None,k_mle=None,xmin_mle=None,mle_status='failed')
    try:
        a = fit_sharp_mp(ev,(m,n),backend='cpu')
        status = ('nonconvergence' if not a['converged'] else 'boundary' if a['alpha_at_bound']
                  else 'no_tail' if a['posterior_k']<2 else 'ok')
        fit.update(alpha=a['alpha'],ok=int(status=='ok'),k=a['posterior_k'],
                   onset=a['tail_onset'],slope_status=status)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        fit['slope_status'] = type(exc).__name__
    try:
        pos = ev[ev > 0]
        b = WWFit(pos)
        if np.isfinite(b.alpha) and b.alpha>1:
            fit.update(alpha_mle=b.alpha,k_mle=len(b.data),xmin_mle=b.xmin,mle_status='ok')
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        fit['mle_status'] = type(exc).__name__
    return fit

def randomized(w,ev,shuffles,seed):
    # Use disjoint RNG streams per matrix. Preserve all entries and shape.
    rng = np.random.default_rng(seed)
    ref = []
    for _ in range(shuffles):
        z = rng.permutation(w.ravel()).reshape(w.shape)
        ref.append(spectrum(z))
    if not np.allclose([x.sum() for x in ref],ev.sum(),rtol=2e-10,atol=0):
        raise ArithmeticError('Permutation changed spectral mass')
    d = [float(js(ev,x)) for x in ref]
    null = [float(js(x,y)) for x,y in itertools.combinations(ref,2)]
    return dict(distance=np.mean(d),distance_sd=np.std(d,ddof=1),baseline=np.mean(null),
                excess=np.mean(d)-np.mean(null),first=d[0],shuffle_seed=seed,
                distances=json.dumps(d),null_distances=json.dumps(null))

def process(task):
    rows = []
    common = None
    for case in cases(task):
        m,n,a,family,r,s = case
        key = case_id(*case)
        w,ev = make_matrix(m,n,a,family,r)
        if ev is None:
            ev = spectrum(w)
        if task[3]=='paired':
            if common is None:
                common = estimates(ev,m,n)
            fit = common
        else:
            fit = estimates(ev,m,n)
        # The same permutation sequence applies across alpha within each design cell.
        metrics = randomized(w,ev,s,seed_for('shuffle',m,n,family,r))
        rows.append(dict(id=key,source='synthetic',family=family,checkpoint='',layer='',
                         m=m,n=n,q=n/m,seed=r,target=a,shuffles=s,**fit,**metrics))
        del w
    return rows

@lru_cache(maxsize=1)
def archive(path):
    return np.load(path,allow_pickle=False)

def process_real(item):
    path,key = item
    w = np.asarray(archive(path)[key],dtype=np.float64)
    m,n = sorted(w.shape)
    if not (60<=m<=n<=6000 and n/m<=10 and np.isfinite(w).all()):
        raise ValueError(f'Unexpected layer {key} with shape {w.shape}')
    family,ckpt,layer = key.split('/',2)
    ev = spectrum(w)
    fit = estimates(ev,m,n)
    metrics = randomized(w,ev,12,seed_for('trained',key))
    return [dict(id='real/'+key,source='real',family=family,checkpoint=ckpt,layer=layer,
                 m=m,n=n,q=n/m,seed='',target=None,shuffles=12,**fit,**metrics)]

def run(args):
    if weightwatcher.__version__!='0.9.3':
        raise RuntimeError('Expected merged PR #413, version 0.9.3')
    if args.real:
        with np.load(args.real,allow_pickle=False) as f:
            tasks = [(args.real,k) for k in sorted(f.files)]
        fn = process_real
    else:
        tasks = slices(args.profile,args.shards)[args.index]
        fn = process
    if not tasks:
        raise ValueError('Empty task list')
    dest = Path(args.out)
    dest.parent.mkdir(exist_ok=True,parents=True)
    writer = None
    count = 0
    with dest.with_suffix('.partial').open('w',newline='') as f, ProcessPoolExecutor(args.workers) as pool:
        for i,rows in enumerate(pool.map(fn,tasks)):
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            count += len(rows)
            if i%10==0 or i+1==len(tasks):
                print(f'{i+1}/{len(tasks)} cells, {count} matrices',flush=True)
    dest.with_suffix('.partial').replace(dest)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--profile',choices=['pilot','full'],default='full')
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--real')
    p.add_argument('--out',required=True)
    run(p.parse_args())
