"""WWFit cutoff selection, varying only the score within each search domain.

Run: PYTHONPATH=../.. python mle.py from grid/ad_compare with the WW 0.9.3
source in ../../weightwatcher and its powerlaw dependency installed.
The spectra are distinct and positive. For each observed threshold u, WWFit's
standard (N>=20) Pareto PDF alpha uses n=h+1, including the threshold itself,
where h counts strict exceedances. WWFit.Ds is the maximum absolute deviation
against i/n, i=0,...,n-1, and includes the threshold. We reuse actual WWFit
arrays without changing any alpha. For a matched-support check, also compute
the two-sided conditional KS on strict exceedances. Compute ordinary AD and
AD/h there too because log F(u) is undefined. AD/h measures a discrepancy
per exceedance and can move the selected cutoff when h varies. Neither is a
calibrated p-value. Native unrestricted reproduces WWFit's own result. All
selectors for a given h_min and domain use identical candidate thresholds;
ties favor the smaller threshold. p80plus is exploratory and restricts the
threshold to u >= the linearly interpolated sample 80th percentile; it neither
fixes u nor redefines AD. This script does not change the installed estimator.
"""
import csv
import json
from pathlib import Path
import numpy as np
from weightwatcher.WW_powerlaw import WWFit


def candidates(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    assert x.shape == (128,) and x[0] > 0 and np.isfinite(x).all() and np.all(np.diff(x) > 0)
    ww = WWFit(x)
    rows = []
    for u, alpha, native in zip(ww.xmins, ww.alphas, ww.Ds, strict=True):
        y = x[x > u]
        h = len(y)
        i = np.arange(1, h+1, dtype=np.float64)
        log_survival = (1-alpha)*np.log1p((y-u)/u)
        cdf = -np.expm1(log_survival)
        ks = max(np.max(i/h - cdf), np.max(cdf - (i-1)/h))
        ad = -h - np.dot(2*i - 1, np.log(cdf) + log_survival[::-1])/h
        rows.append(dict(cutoff=u, alpha=alpha, n=h+1, h=h, native_ks=native,
                         strict_ks=ks, ad=ad, ad_per_h=ad/h))
    selected = min(rows, key=lambda r:r['native_ks'])
    assert (selected['cutoff'], selected['alpha'], selected['native_ks']) == (ww.xmin, ww.alpha, ww.D)
    return rows


def select(matrix, x):
    rows = candidates(x)
    p80 = np.quantile(x, .8, method='linear')
    for domain, minimum in [('unrestricted',1), ('all',10), ('all',11),
                            ('p80plus',10), ('p80plus',11)]:
        eligible = [r for r in rows if r['h'] >= minimum and
                    (domain != 'p80plus' or r['cutoff'] >= p80)]
        for criterion in ('native_ks','strict_ks','ad','ad_per_h'):
            chosen = min(eligible, key=lambda r:(r[criterion], -r['h']))
            yield dict(matrix=matrix, domain=domain, h_min=minimum, criterion=criterion,
                       candidates=len(eligible), p80=p80, **chosen)


def main():
    spectra = json.loads(Path('../spectra.json').read_text())
    rows = [r for m in sorted(spectra) for r in select(m,spectra[m])]
    assert len(rows) == 8 * 20
    with Path('mle.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
