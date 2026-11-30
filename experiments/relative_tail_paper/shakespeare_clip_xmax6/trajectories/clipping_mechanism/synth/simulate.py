"""Benchmark strict-six with known spectral distributions; fits no network weights."""
from __future__ import annotations
import argparse
from ctypes import CDLL, POINTER, Structure, byref, c_double, c_int
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRIALS = 3000
SEED = 20261130


class Fit(Structure):
    _fields_ = [('a', c_double), ('D', c_double), ('xmin', c_double),
                ('k', c_int), ('removed', c_int)]


def make_spectrum(rng, model, n, alpha, planted):
    if model == 'two_regime':
        # P(X >= 1) = 1/8; survival is continuous at x=1. The jump is in slope.
        p, lower_alpha = 0.125, 1.6
        u = 1 - rng.random(n)
        return np.sort(np.where(u < p, (p / u) ** (1 / (alpha - 1)),
                                (p / u) ** (1 / (lower_alpha - 1))))
    core = 1 + rng.pareto(alpha - 1, n-planted)
    if planted:
        # Guaranteed explicit gap: every planted value >= 5*largest realized core eigenvalue.
        detached = 5 * core.max() * (1 + rng.pareto(7-1, planted))
        return np.sort(np.concatenate((core, detached)))
    return np.sort(core)


def make_cases():
    return [(model, n, alpha, planted)
            for n in (64, 128)
            for model, alphas, counts in [
                ('pareto', (2.05, 2.2, 3., 4., 6.), (0,)),
                ('detached', (2.2, 4.), (2, 6)),
                ('two_regime', (4.,), (0,))]
            for alpha in alphas for planted in counts]


def verify(fits, x, raw, clip):
    wwraw, _, wwclip = fits(x)
    for a,b in [(raw,wwraw),(clip,wwclip)]:
        assert (a.k,a.removed) == (b['k_retained'],b['actual_removed']), (a.k,a.removed,b)
        np.testing.assert_allclose([a.a,a.D,a.xmin],
                                   [b['alpha'],b['D'],b['xmin']], rtol=1e-9, atol=1e-11)


def wilson(c, n):
    p, z = c/n, 1.95996398454
    mid = p + z*z/(2*n)
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return max(0., (mid-radius)/(1+z*z/n)), min(1., (mid+radius)/(1+z*z/n))


def summarize(rows):
    out=[]
    for (model,n,alpha,m),g in rows.groupby(['model','n','alpha','planted'],sort=False):
        changed=g.removed>0
        new_cross=(g.raw_a>=2)&(g.clip_a<2)
        count=len(g)
        summary=dict(model=model,n=n,alpha=alpha,planted=m,trials=count,
                  raw_median=g.raw_a.median(),clip_median=g.clip_a.median(),
                  raw_abs_error_mean=(g.raw_a-alpha).abs().mean(),
                  clip_abs_error_mean=(g.clip_a-alpha).abs().mean(),
                  clipped_med_raw_k=g.loc[changed,'raw_k'].median(),
                  clipped_med_clip_k=g.loc[changed,'clip_k'].median(),
                  raw_below2=int((g.raw_a<2).sum()),clip_below2=int((g.clip_a<2).sum()),
                  clips_new_below2=int(new_cross.sum()),
                  clips_new_below2_lower_cutoff=int((new_cross&(g.clip_xmin<1)).sum()) if model=='two_regime' else None,
                  clips_raw_upper_to_lower=int((changed&(g.raw_xmin>=1)&(g.clip_xmin<1)).sum()) if model=='two_regime' else None,
                  clips_raw_upper_to_lower_new_below2=int((new_cross&(g.raw_xmin>=1)&(g.clip_xmin<1)).sum()) if model=='two_regime' else None,
                  clips_closer_to_alpha=int((changed&((g.clip_a-alpha).abs()<(g.raw_a-alpha).abs())).sum()),
                  clips_ks_increased=int((changed&(g.clip_D>g.raw_D)).sum()),
                  recovered_exact=int((g.removed==m).sum()) if m else None)
        for field, mask in [('accepted',changed),('new_below2',new_cross)]:
            hits=int(mask.sum()); low,high=wilson(hits,count)
            summary.update({field:hits,field+'_rate':hits/count,field+'_lo95':low,field+'_hi95':high})
        out.append(summary)
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter-dir',type=Path,required=True,help='directory containing the validated WeightWatcher 0.7.7 adapter.py')
    parser.add_argument('--trials',type=int,default=TRIALS)
    parser.add_argument('--out',type=Path,default=ROOT)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.adapter_dir.resolve()))
    from adapter import fit_spectrum
    from importlib.metadata import version
    start=time.monotonic()
    checks=0
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        shared=Path(tmp)/'strict.so'
        subprocess.run(['cc','-std=c99','-O3','-shared','-fPIC',str(ROOT/'ww_strict.c'),'-o',str(shared),'-lm'],check=True)
        run=CDLL(str(shared)).evaluate
        run.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS'),c_int,POINTER(Fit),POINTER(Fit)]
        run.restype=None
        for case,(model,n,alpha,m) in enumerate(make_cases()):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,case]))
            checked_types=set()
            for trial in range(args.trials):
                x=make_spectrum(rng,model,n,alpha,m)
                raw,clip=Fit(),Fit();run(x,n,byref(raw),byref(clip))
                audit=(clip.removed, raw.a>=2 and clip.a<2)
                if trial<3 or audit not in checked_types:
                    verify(fit_spectrum,x,raw,clip); checks+=1;checked_types.add(audit)
                rows.append((model,n,alpha,m,trial,raw.a,clip.a,raw.D,clip.D,raw.xmin,clip.xmin,raw.k,clip.k,clip.removed,int((x>=1).sum()) if model=='two_regime' else n-m))
    cols=['model','n','alpha','planted','trial','raw_a','clip_a','raw_D','clip_D','raw_xmin','clip_xmin','raw_k','clip_k','removed','n_upper_or_core']
    data=pd.DataFrame(rows,columns=cols)
    data.to_csv(args.out/'trials.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':4})
    summarize(data).to_csv(args.out/'summary.csv',index=False,float_format='%.9g')
    meta={'trials':len(data),'cases':len(make_cases()),'production_spectra_compared':checks,'elapsed_seconds':round(time.monotonic()-start,3),'master_seed':SEED,'WW_version':version('weightwatcher'),'numpy_version':np.__version__,'validation':'Raw and strict alpha, KS and xmin relative tol 1e-9/absolute tol 1e-11. k/removals exact.'}
    (args.out/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)


if __name__=='__main__':
    main()
