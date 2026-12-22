"""Evaluate a frozen CCC pilot. All contrasts use the same held-out images."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from scipy.stats import binomtest

from train import data


def checked_arrays(directory, stem, spec):
    path = directory / (stem + '.npz')
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec[stem + '_sha256']:
        raise ValueError(f'Changed after freeze: {path}')
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k].astype(np.float64) for k in arrays.files}


def predict(x, model, p, factors):
    """Run the low-rank products directly. Count all stored scalars per model."""
    params = sum(w.size for w in p)
    for layer, (w, b) in enumerate(zip(p[:4:2], p[1:4:2]), 1):
        key = model[f'fc{layer}']
        k = model[f'rank{layer}']
        if key is None:
            assert k == min(w.shape)
            x = x @ w.T
        else:
            left, right = factors[key + '_L'], factors[key + '_R']
            assert left.shape == (w.shape[0], k) and right.shape == (k, w.shape[1])
            x = (x @ right.T) @ left.T
            params += left.size + right.size - w.size
        x = np.maximum(x + b, 0)
    return x @ p[4].T + p[5], params


def paired(d):
    """Pointwise 95% paired percentile bootstrap, conditional on trained models.

    Integer image-level contrasts allow exact resampling of their histogram.
    These intervals quantify image variation only, without multiplicity adjustment.
    """
    values, counts = np.unique(d, return_counts=True)
    rng = np.random.default_rng(413)
    boot = rng.multinomial(d.size, counts / d.size, size=20000)
    lo, hi = np.percentile((boot @ values) * 100 / d.size, [2.5, 97.5])
    return 100 * d.sum() / d.size, lo, hi


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def evaluate(directory):
    spec = json.loads((directory / 'frozen.json').read_text())
    info = dict(dataset=spec['dataset'], seed=spec['seed'])
    models = spec['models']
    weights = checked_arrays(directory, 'weights', spec)
    p = [weights[f'arr_{i}'] for i in range(6)]
    factors = checked_arrays(directory, 'factors', spec)
    ids = [m['id'] for m in models]
    assert len(ids) == len(set(ids))
    main = {(m['method'], m['layers']): m for m in models if m['primary']}
    # Both means combining precisely the independently selected factors.
    for method in ('svd', 'first', 'ccc'):
        for layer in ('FC1', 'FC2'):
            key = layer.lower()
            assert main[method, 'both'][key] == main[method, layer][key]
    assert main['adaptive', '12']['fc1'] == main['ccc', 'FC1']['fc1']
    assert main['adaptive', '21']['fc2'] == main['ccc', 'FC2']['fc2']

    x, y = data(spec['dataset'], test=True)
    x = x.astype(np.float64)
    full = sum(w.size for w in p)
    preds, errors, rows = [], {}, []
    for m in models:
        logits, params = predict(x, m, p, factors)
        assert np.isfinite(logits).all()
        preds.append(logits.argmax(1).astype(np.uint8))
        err = errors[m['id']] = (preds[-1] != y).astype(np.int32)
        ce = -log_softmax(logits, axis=1)[np.arange(len(y)), y].mean()
        rows.append(dict(m, **info, errors=err.sum(), error_pct=100 * err.sum() / len(y),
                         ce=ce, params=params, savings_pct=100 * (full - params) / full))
    np.savez_compressed(directory / 'predictions.npz', ids=ids, y=y, predictions=preds)
    svd = {(m['layers'], m['rank1'], m['rank2']): m['id'] for m in models if m['method'] == 'svd'}
    for row in rows:
        ref = wins = losses = delta = lo = hi = prob = None
        if row['method'] in ('first', 'ccc', 'adaptive'):
            layers = 'both' if row['method'] == 'adaptive' else row['layers']
            ref = svd[layers, row['rank1'], row['rank2']]
            diff = errors[row['id']] - errors[ref]
            wins, losses = int((diff < 0).sum()), int((diff > 0).sum())
            delta, lo, hi = paired(diff)
            prob = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
        row.update(svd_id=ref, wins_vs_svd=wins, losses_vs_svd=losses,
                   delta_vs_svd_pp=delta, lo95_pp=lo, hi95_pp=hi, mcnemar_p=prob)
        if row['primary']:
            print(row['id'], f"{row['error_pct']:.2f}% error", row['params'], 'parameters')
    write_csv(directory / 'results.csv', rows)
    interactions = []
    for method in ('svd', 'first', 'ccc'):
        both, one, two = (errors[main[method, layer]['id']] for layer in ('both', 'FC1', 'FC2'))
        delta, lo, hi = paired(both - one - two + errors[main['dense', 'dense']['id']])
        interactions.append(dict(**info, method=method, interaction_pp=delta, lo95_pp=lo, hi95_pp=hi))
    write_csv(directory / 'interactions.csv', interactions)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
