"""Check the saved Thamm seed batches and reconstruct paired bootstrap results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

TOTAL = 7 * 360


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def draws(x, fit, seed, count=360, scalar=False):
    # Keep the RandomState sequence and order of operations used by the archive.
    rng = np.random.RandomState(seed)
    bulk = x[x < fit['xmin']]
    for _ in range(count):
        b = int(np.sum(rng.rand(len(x)) < len(bulk) / len(x)))
        u = rng.rand(len(x)-b)
        exponent = 1 / (1-fit['alpha'])
        powered = np.array([math.pow(t, exponent) for t in u]) if scalar else u**exponent
        tail = powered * fit['xmin']
        yield np.sort(np.concatenate([rng.choice(bulk, size=b), tail]))


def stats(ds, D, B):
    ds = np.sort(np.asarray(ds, float))
    h = int(np.count_nonzero(ds >= D))
    v = len(ds)
    assert np.isfinite(ds).all() and 0 < v <= B
    ci = binomtest(h, v).proportion_ci()
    return dict(planned=B, valid=v, exceed=h, p_lower=(1+h)/(1+B),
                p_upper=(1+h+B-v)/(1+B),
                p_plus_one=(1+h)/(1+B) if v == B else None,
                p_interpolated=float(1-np.interp(D, ds, np.arange(B)/B)) if v == B else None,
                mc_lower=ci.low if v == B else None, mc_upper=ci.high if v == B else None)


def batches(src, label, sha, obs):
    data = {}
    paths = [src/f'thamm-exact-{label}', *src.glob(f'thamm-recovery-{label}-ID*')]
    for folder in paths:
        if (folder/'summary.json').exists():
            s = read(folder/'summary.json')
            assert s['input_sha256'] == sha
            for k in ['D', 'alpha', 'xmin', 'k']:
                np.testing.assert_allclose(s[k], obs[k], rtol=1e-9, atol=1e-12)
        for path in sorted(folder.glob('ID*.npy')):
            seed = int(path.stem[2:])
            assert seed not in data and 1 <= seed <= 7
            ds = np.load(path, allow_pickle=False)
            assert ds.shape == (360,) and np.isfinite(ds).all() and np.all(np.diff(ds) >= 0)
            data[seed] = ds
    return data


def audit(src, out):
    rows, historical = [], []
    for folder in sorted(src.glob('thamm-common-null-*')):
        s = read(folder/'summary.json')
        model, fc, variant = s['model'], s['fc'], s['variant']
        base = dict(model=model, fc=fc, variant=variant, input_sha256=s['input_sha256'])
        x = np.sort(np.load(src/f'htsr-{model}'/f'fc{fc}.npy', allow_pickle=False))
        if variant == 'trimmed':
            x = x[:-1]
        assert digest(x) == s['input_sha256']
        old, sharp = s['conventional_null'], s['observed_sharp']
        data = batches(src, f'baseline-{model}-fc{fc}-{variant}', digest(x), old)
        seeds = sorted(data)
        with (folder/'sharp_refits.csv').open() as fp:
            refits = list(csv.DictReader(fp))
        assert len(refits) == TOTAL
        matches = 0
        for seed in range(1, 8):
            for rep, sample in enumerate(draws(x, old, seed)):
                r = refits[(seed-1)*360+rep]
                assert (int(r['batch']), int(r['rep'])) == (seed, rep)
                matches += int(digest(sample) == r['sample_sha256'])
        # NumPy 1.26.4 may dispatch power to AVX512 or scalar libm.
        # Track both bitwise results without changing any archived statistic.
        vector_matches = matches
        if matches < TOTAL:
            scalar_matches = sum(
                digest(y) == refits[(seed-1)*360+j]['sample_sha256']
                for seed in range(1,8)
                for j,y in enumerate(draws(x, old, seed, scalar=True)))
            matches = max(matches, scalar_matches)
        base.update(regenerated_hashes=matches, total_hashes=TOTAL, numpy_hashes=vector_matches)
        for scope, use in [('all', range(1,8)), ('matched', seeds)]:
            plan = 360 * len(use)
            d = np.concatenate([data[k] for k in use if k in data])
            info = dict(base, scope=scope, mle_seeds=','.join(map(str,seeds)))
            rows.append(dict(info, method='Thamm_MLE_KS_xmax', alpha=old['alpha'],
                             k=old['k'], D=old['D'], **stats(d, old['D'], plan)))
            for key in ('unbounded','xmax_conditioned'):
                field = 'D_'+key
                vals = [float(r[field]) for r in refits if int(r['batch']) in use and r[field]]
                result = stats(vals, sharp[field], plan)
                if scope == 'all':
                    for name in ['valid','exceed']:
                        assert result[name] == s[key][name]
                rows.append(dict(info, method='Sharp_MP_'+key, alpha=sharp['alpha'],
                                 k=sharp['k'], D=sharp[field], **result))
    assert len(rows) == 24*6
    save(out/'paired.csv', rows)
    for fc in [1, 2, 3]:
        folder = src/f'thamm-historical-observed-fc{fc}'
        rec = read(folder/'observed_replay.json')
        obs = next(r for r in rec['rows'] if r['mode'] == 'float32_thin')
        x = np.sort(np.load(folder/'float32_thin.npy', allow_pickle=False))
        r = dict(fc=fc, input_sha256=digest(x), alpha=obs['alpha'], D=obs['D'],
                 archived_p=obs['archived_p'], reported_p=obs['reported_p'],
                 fresh_draws=0, fresh_interpolated_p=None)
        if fc <= 2:
            data = batches(src, f'historical-vgg19-fc{fc}-full', digest(x), obs)
            z = stats(np.concatenate(list(data.values())), obs['D'], TOTAL)
            r.update(fresh_draws=z['valid'], fresh_interpolated_p=z['p_interpolated'])
        elif (src/'thamm-historical-fresh-fc3').is_dir():
            fc3 = src/'thamm-historical-fresh-fc3'
            ds = [np.load(fc3/f'fresh_ID{i}.npy', allow_pickle=False) for i in range(1,8)]
            assert all(v.shape == (360,) for v in ds)
            z = stats(np.concatenate(ds), obs['D'], TOTAL)
            r.update(fresh_draws=z['valid'], fresh_interpolated_p=z['p_interpolated'])
        if r['fresh_draws']:
            np.testing.assert_allclose(r['fresh_interpolated_p'], r['archived_p'], atol=1e-12)
        historical.append(r)
    save(out/'historical_vgg19.csv', historical)
    print('Common-null bitwise matches',sum(r['regenerated_hashes'] for r in rows[::6]),'of',24*TOTAL)
    for r in rows:
        if r['scope']=='matched' and r['variant']=='full' and not r['method'].endswith('conditioned'):
            print(r['model'], r['fc'], r['method'], r['valid'], r['p_lower'], r['p_upper'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit(args.source, args.output)
