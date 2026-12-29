"""Refit observed and seed-1 replicate-0 VGG19 spectra by both archived methods."""
import contextlib
import csv
import io
from pathlib import Path
import sys

import numpy as np
import powerlaw

from audit import digest, draws, read, save
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'power_law_fit'))
import grid


def conventional(x):
    with contextlib.redirect_stdout(io.StringIO()):
        p = powerlaw.Fit(x, xmax=np.max(x), verbose=False).power_law
        return float(p.D)


def sharp(x, shape):
    f = grid.fit(x, shape, ('sharp', 'effective', 'free', 'survival_slope'))
    if not f or not f['converged']:
        raise ValueError('Sharp MP did not converge')
    cutoff = max(f['tail_onset'], f['bulk_mean']*(1+np.sqrt(f['q']))**2)
    y = x[x >= cutoff]
    if len(y) < 10:
        raise ValueError('Insufficient uncontaminated tail support')
    F = -np.expm1(-(f['alpha']-1)*np.log(y/cutoff))
    i = np.arange(len(y))
    return float(max(np.max(abs(F-i/len(y))), np.max(abs(F-(i+1)/len(y)))))


def replay(src, out):
    rows = []
    for fc in [1,2,3]:
        label = f'vgg19-fc{fc}-full'
        x = np.sort(np.load(src/'htsr-vgg19'/f'fc{fc}.npy', allow_pickle=False))
        folder = src/f'thamm-common-null-{label}'
        s = read(folder/'summary.json')
        sample = next(draws(x, s['conventional_null'], 1, 1))
        with (folder/'sharp_refits.csv').open() as fp:
            r = next(csv.DictReader(fp))
        assert (r['batch'],r['rep']) == ('1','0')
        ds = np.load(src/f'thamm-exact-baseline-{label}'/'ID1.npy', allow_pickle=False)
        for kind, spec, dref, cref, sha in [
                ('observed', x, s['observed_sharp']['D_unbounded'],
                 [s['conventional_null']['D']], s['input_sha256']),
                ('seed1_rep0', sample, float(r['D_unbounded']), ds, r['sample_sha256'])]:
            sharp_D, mle_D = sharp(spec, s['shape']), conventional(spec)
            # Historical MLE distances were saved in sorted order. Membership is
            # a necessary check only. The Sharp MP records retain replicate order.
            mle_delta = float(np.min(np.abs(np.array(cref) - mle_D)))
            delta = abs(sharp_D - dref)
            rows.append(dict(fc=fc, kind=kind, hash_match=digest(spec)==sha,
                             MLE_D=mle_D, MLE_nearest_delta=mle_delta,
                             Sharp_D=sharp_D, Sharp_delta=delta,
                             distance_match=delta < 1.e-5 and mle_delta < 1.e-7))
            print(rows[-1], flush=True)
    save(out/'recheck.csv', rows)
    if not all(r['distance_match'] for r in rows):
        raise RuntimeError('Review the discrepancies in recheck.csv')


if __name__ == '__main__':
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
