"""Audit test predictions and paired changes from the dense checkpoint.

Resample 1,024-character chunks in pairs, including every partial final
chunk at its actual length. Pointwise intervals measure text variation for
this checkpoint. They do not capture seed variation or adjust for selection.
"""
import csv
from pathlib import Path
import sys

import numpy as np


def audit(root):
    root = Path(root)
    with (root / 'test.csv').open(newline='') as f:
        scores = list(csv.DictReader(f))
    refs = {r['name']: r for r in scores}
    assert len(refs) == len(scores) and 'dense' in refs
    size = int(refs['dense']['bytes'])
    output = []
    with np.load(root / 'arrays.npz', allow_pickle=False) as a:
        y = a['target']
        assert y.ndim == 1 and y.size and y.dtype.kind in 'iu'
        assert 0 <= y.min() <= y.max() < 65
        base = a['pred_dense']
        before = base == y
        starts = np.arange(0, len(y), 16 * 64)
        lengths = np.diff(np.append(starts, len(y)))
        rng = np.random.default_rng(1340)
        # Identical chunk multiplicities for the dense and compressed scores.
        weights = rng.multinomial(len(starts), np.full(len(starts), 1 / len(starts)), 2000)
        denom = weights @ lengths

        def bootstrap(values):
            return (weights @ np.add.reduceat(values.astype(float), starts)) / denom

        loss0 = a['loss_dense'].astype(float)
        ppl0 = np.exp(bootstrap(loss0))
        for name, row in refs.items():
            pred = a['pred_' + name]
            loss = a['loss_' + name].astype(float)
            assert pred.shape == loss.shape == y.shape and pred.dtype.kind in 'iu'
            assert 0 <= pred.min() <= pred.max() < 65
            assert np.isfinite(loss).all() and np.min(loss) >= 0
            correct = pred == y
            assert int(row['targets']) == y.size and int(row['correct']) == correct.sum()
            assert int(row['changed']) == (pred != base).sum()
            assert int(row['bytes']) > 0
            actual = [loss.mean(), np.exp(loss.mean()), 100 * correct.mean(),
                      100 * (1 - int(row['bytes']) / size)]
            saved = [float(row[k]) for k in ('nll', 'ppl', 'accuracy_pct', 'saved_pct')]
            np.testing.assert_allclose(actual, saved, atol=1e-6, rtol=1e-6, err_msg=name)
            delta = correct.astype(int) - before.astype(int)
            lo, hi = np.percentile(np.exp(bootstrap(loss)) - ppl0, [2.5, 97.5])
            left, right = np.percentile(100 * bootstrap(delta), [2.5, 97.5])
            output.append(dict(name=name, fixes=(delta > 0).sum(), regressions=(delta < 0).sum(),
                               delta_ppl=actual[1] - np.exp(loss0.mean()), ppl_lo95=lo, ppl_hi95=hi,
                               delta_acc_pp=100 * delta.mean(), acc_lo95_pp=left, acc_hi95_pp=right))
    with (root / 'paired.csv').open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(output[0]))
        out.writeheader()
        out.writerows(output)
    print('Verified', len(output), 'test rows on', len(y), 'targets in', len(starts), 'chunks')


if __name__ == '__main__':
    audit(sys.argv[1])
