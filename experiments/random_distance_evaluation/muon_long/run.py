"""Compare the frozen table with direct fits. One source arm per worker job."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from prepare import SOURCES, checkpoints, require, verify_table
import bench
from lookup.lookup import estimate
from weightwatcher.WW_silverstein import NoValidStarts, fit_silverstein


def silverstein(x, m, n):
    try:
        r = fit_silverstein(x, (m, n), backend='cpu', init='full_ad')
        status = 'ok' if r['converged'] and not r['alpha_at_bound'] else 'unresolved'
    except NoValidStarts as exc:
        r = exc.diagnostics
        status = 'boundary' if r.get('alpha_at_bound') else 'no_valid_start'
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        r = {}
        status = f'{type(exc).__name__} {exc}'
    if r:
        require(r['init_source'] == 'full_ad' and r['grid_candidates'] == 13300,
                'Unexpected Silverstein initialization')
    return dict(silver=r.get('alpha') if status == 'ok' else None, silver_status=status,
                silver_k=r.get('k'), silver_cutoff=r.get('empirical_cutoff'),
                silver_population_onset=r.get('population_onset'), silver_cost=r.get('cost'),
                grid_alpha=r.get('init_raw'), grid_ad=r.get('grid_ad'),
                grid_null_ad=r.get('grid_null_ad'), grid_null_model=r.get('grid_null_model'),
                grid_candidates=r.get('grid_candidates'), grid_clipped=r.get('init_clipped'),
                grid_beats_null=r['grid_ad'] < r['grid_null_ad'] if r else None)


def lookup(m, n, d):
    r = estimate(m, n, d, 'mixture')
    return (r['pred'] if r['flag'] == 'unique' else None, r['flag'], r['ref_m'], r['ref_q'])


def analyze(task):
    meta, block, role, raw = task
    h = hashlib.sha256(raw.tobytes(order='C')).hexdigest()
    w = raw.astype(np.float64)
    m, n = sorted(w.shape)
    x = bench.spectrum(w)
    d = bench.randomized(w, x, 12, bench.seed_for('muon', h))
    first, flag, ref_m, ref_q = lookup(m, n, d['first'])
    many, flag12, _, _ = lookup(m, n, d['distance'])
    a = bench.estimates(x, m, n)
    return dict(**meta, block=block, role=role, rows=w.shape[0], cols=w.shape[1],
                weight_sha256=h, m=m, n=n, q=n/m,
                lookup=first, lookup_flag=flag, lookup12=many, lookup12_flag=flag12,
                ref_m=ref_m, ref_q=ref_q, distance=d['first'], distance12=d['distance'],
                shuffle_seed=d['shuffle_seed'], distances=d['distances'], null_mean=d['baseline'],
                shuffle_sd=d['distance_sd'], spectrum=json.dumps(x.tolist()),
                slope=a['alpha'] if a['ok'] else None, slope_status=a['slope_status'],
                slope_raw=a['alpha'], slope_k=a['k'], slope_onset=a['onset'],
                mle=a['alpha_mle'], mle_status=a['mle_status'], mle_k=a['k_mle'],
                mle_cutoff=a['xmin_mle'], **silverstein(x, m, n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=SOURCES)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    verify_table()
    require(bench.weightwatcher.__version__ == '0.9.3', 'Unexpected WW version')
    tasks = [(info, *mat) for info, group in checkpoints(args.arm, args.cache) for mat in group]
    require(len(tasks) == SOURCES[args.arm]['n_steps'] * 28, 'Wrong task count')
    # Contiguous aspect ratios let each process reuse the unmodified WW AD bank.
    tasks.sort(key=lambda t: max(t[-1].shape) / min(t[-1].shape))
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / (args.arm + '.part')
    print(args.arm, len(tasks), 'matrices including packed views', flush=True)
    with tmp.open('w', newline='') as f, ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(analyze, tasks, chunksize=4), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if i % 100 == 0 or i == len(tasks):
                print(args.arm, i, '/', len(tasks), flush=True)
                f.flush()
    tmp.replace(args.out / (args.arm + '.csv'))
    print('Complete', args.arm, os.environ.get('GITHUB_SHA', 'local'))


if __name__ == '__main__':
    main()
