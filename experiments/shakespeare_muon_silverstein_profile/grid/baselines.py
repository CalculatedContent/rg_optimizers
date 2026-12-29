"""Independent empirical cutoff and WeightWatcher baselines on the eight K/Q spectra.

Run with PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 python baselines.py in this folder.
Each distinct observed positive cutoff u is eligible if h=#(x>u) is at least
the stated minimum. Fit PDF alpha = 1 + h/sum(log(x/u)) using strict exceedances,
then minimize two-sided conditional KS, ordinary Anderson-Darling (AD), or AD/h.
Tie-break on larger h. Neither the threshold observation nor ties enter the fit.
These diagnostics are in-sample, without iid significance assumptions. AD and
AD/h select over different sample sizes and need not give the same answer.
Slope cutoff is its sample mixture onset. Silverstein cutoff is WW's empirical
rank proxy (k-th largest), distinct from its population onset. h always means
strict sample exceedances of the reported cutoff. The two WW values of k
represent a contiguous prefix and rounded population fraction respectively.
A blank estimate with an unresolved status records a WW failure, not an alpha
of zero. No clipping or replacement of failed Silverstein estimates is applied.
"""
import csv
import json
from pathlib import Path
import numpy as np
from weightwatcher import WW_silverstein as ss, WW_sharp_mp as mp


def scan(x, hmin=10):
    x = np.sort(np.asarray(x, dtype=float))
    rows = []
    for u in np.unique(x[x > 0]):
        y = x[x > u]
        h = len(y)
        if h < hmin:
            break
        logs = np.log1p((y-u)/u)
        alpha = 1 + h/logs.sum()
        log_survival = -(alpha-1)*logs
        cdf = -np.expm1(log_survival)
        i = np.arange(1, h+1)
        ks = max(np.max(i/h-cdf), np.max(cdf-(i-1)/h))
        ad = -h - np.dot(2*i-1, np.log(cdf) + log_survival[::-1])/h
        rows.append(dict(cutoff=u, alpha=alpha, h=h, ks=ks, ad=ad, ad_normalized=ad/h))
    return rows


def compare(name, x):
    x = np.sort(np.asarray(x, dtype=float))
    assert x.shape == (128,) and np.isfinite(x).all() and x.min() > 0
    shape = (len(x), len(x))
    row = dict(matrix=name)
    slope = mp.fit_sharp_mp(x, shape)
    t = slope['tail_onset']
    status = ('nonconverged' if not slope['converged'] else
              'bound' if slope['alpha_at_bound'] else 'ok')
    row.update(slope_status=status, slope_cutoff=t, slope_alpha=slope['alpha'],
               slope_h=int(np.sum(x > t)), slope_k=slope['k'],
               slope_posterior_k=slope['posterior_k'], slope_tail_weight=slope['tail_weight'])
    row.update(ww_status='ok', ww_cutoff=None, ww_alpha=None, ww_h=None, ww_k=None,
               ww_population_onset=None, ww_population_fraction=None,
               ww_init_alpha=None, ww_tail_ks=None, ww_scoring_h=None)
    try:
        fit = ss.fit_silverstein(x, shape)
        u = fit['empirical_cutoff']
        row.update(ww_cutoff=u, ww_alpha=fit['alpha'], ww_h=int(np.sum(x>u)),
                   ww_k=fit['k'], ww_population_onset=fit['population_onset'],
                   ww_population_fraction=fit['population_fraction'])
    except ss.NoValidStarts as error:
        fit = error.diagnostics
        row['ww_status'] = 'unresolved_bound' if fit.get('alpha_at_bound') else 'unresolved_starts'
    row.update(ww_init_alpha=fit.get('init_raw'), ww_tail_ks=fit.get('tail_ks'),
               ww_scoring_h=fit.get('tail_count'))
    rows = scan(x)
    for minimum in (10, 11):
        for score in ('ks', 'ad', 'ad_normalized'):
            choice = min((r for r in rows if r['h'] >= minimum),
                         key=lambda r: (r[score], -r['h']))
            prefix = f'hill_{score}{minimum}_'
            row.update({prefix+k: v for k,v in choice.items()})
    return row


def main():
    spectra = json.loads(Path('spectra.json').read_text())
    names = [f'{r}{i}' for r in 'KQ' for i in range(4)]
    assert set(names) == set(spectra)
    out = Path('results/baselines.csv')
    out.parent.mkdir(exist_ok=True)
    with out.open('w', newline='') as f:
        for i, name in enumerate(names):
            row = compare(name, spectra[name])
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(name, row['ww_status'], row['ww_alpha'], row['hill_ks10_alpha'], flush=True)


if __name__ == '__main__':
    main()
