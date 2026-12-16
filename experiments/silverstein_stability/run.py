"""Reproducible sharded runner. Output includes every attempt and exclusion."""
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import time

import numpy as np
import scipy
import prepare_ww
import ss_forward
from estimators import run_one, VARIANTS

HERE = Path(__file__).resolve().parent
DATASETS = ('ijepa','ijepa2','mnist','mlp','wiki103','shakespeare','setol','vgg','synthetic')


def cases(dataset, cache=HERE):
    if dataset == 'synthetic':
        from ss_synthetic import iter_cases
    elif dataset == 'mnist':
        from ss_mnist import iter_cases
    elif dataset in ('vgg','setol'):
        from ss_extra import iter_cases
    elif dataset == 'shakespeare':
        from ss_shakespeare import iter_cases
    elif dataset == 'ijepa2':
        from ss_ijepa2 import iter_cases
    else:
        from ss_real import iter_cases
    yield from iter_cases(dataset, cache)


def stress(meta):
    # Fixed sample independent of solver results, plus previously known hard layer.
    return (meta['dataset'] in ('mlp','mnist') or meta['case'] in
            ('ijepa_L31_mlp_down', 'ijepa2_L31_mlp_down') or
            int(hashlib.sha256(meta['case'].encode()).hexdigest(), 16) % 6 == 0)


def tasks(datasets, cache, index, count, variants, smoke):
    for d in datasets:
        for i, (meta, y) in enumerate(cases(d, cache)):
            if smoke and i >= 4:
                break
            if i % count != index:
                continue
            meta['spectrum_sha256'] = hashlib.sha256(np.sort(y).astype('<f8').tobytes()).hexdigest()
            yield meta, y, variants, (stress(meta) or smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    parser.add_argument('--cache', type=Path, default=HERE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    if not 0 <= a.index < a.count or len(set(a.datasets)) != len(a.datasets):
        parser.error('Invalid dataset list or shard')
    prepare_ww.prepare()
    ss_forward.build()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               weightwatcher=prepare_ww.REV, machine=platform.machine(), index=a.index, count=a.count,
               datasets=a.datasets, variants=a.variants, smoke=a.smoke)
    a.output.with_suffix('.json').write_text(json.dumps(env, indent=2))
    work = tasks(a.datasets, a.cache, a.index, a.count, a.variants, a.smoke)
    start = time.monotonic()
    with mp.get_context('fork').Pool(a.workers) as pool, a.output.open('w') as out:
        for i, result in enumerate(pool.imap_unordered(run_one, work), 1):
            print(json.dumps(result, allow_nan=False, separators=(',',':')), file=out, flush=True)
            print(i, result['meta']['case'], result['screen'], len(result['rows']),
                  round(time.monotonic()-start,1), flush=True)


if __name__ == '__main__':
    main()
