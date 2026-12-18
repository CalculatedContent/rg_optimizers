"""Audit archived pairs only after every #413 fit and summary is complete."""
from pathlib import Path

import numpy as np
import pandas as pd


NEW = '8a82ea0e8c9e46c3f347499b74e16080ef19e474'
OLD = '13301de90abbefe97aafc47989fe060d699aea3b'
OUT = Path('comparison')


def read(path):
    return pd.read_csv(path, low_memory=False, float_precision='round_trip')


def pair(old, new, keys):
    frame = old.merge(new, on=keys, how='outer', validate='1:1',
                      suffixes=('_default', '_full_ad'), indicator='paired')
    return frame


def changes(frame, fields):
    for field in fields:
        a, b = frame[field + '_default'], frame[field + '_full_ad']
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            frame[field + '_changed'] = ~np.isclose(a, b, rtol=1e-7, atol=1e-10, equal_nan=True)
        else:
            frame[field + '_changed'] = ~(a.eq(b) | (a.isna() & b.isna()))
    return frame


def compare():
    OUT.mkdir(exist_ok=True)
    old, new = [read(Path(root)/'summary.csv') for root in ('frozen', 'fresh')]
    for frame, rev in ((old, OLD), (new, NEW)):
        assert len(frame) == 2699 and frame.id.nunique() == 884
        assert frame.revision.eq(rev).all()
        assert frame.requested.eq(frame.status.eq('ok') * 360).all()
        assert frame.query("method == 'Thamm_MLE'").requested.sum() == 318240
    observed = pair(old, new, ['group', 'id', 'input_sha256', 'seed', 'method'])
    assert observed.paired.eq('both').all()
    check = ['status', 'alpha', 'ks', 'k_test', 'k_keep', 'valid', 'exceed', 'decision']
    changes(observed, check)
    observed.to_csv(OUT/'observed_paired.csv', index=False)
    observed['accepted_default'] = observed.status_default.eq('ok')
    observed['accepted_full_ad'] = observed.status_full_ad.eq('ok')
    observed['lost'] = observed.accepted_default & ~observed.accepted_full_ad
    observed['gained'] = observed.accepted_full_ad & ~observed.accepted_default
    fields = ['accepted_default', 'accepted_full_ad', 'lost', 'gained'] + [f+'_changed' for f in check]
    grouped = observed.groupby(['group', 'method'])[fields].sum()
    grouped.to_csv(OUT/'observed_changes.csv')
    print(observed.groupby('method')[fields].sum().to_string())
    # Paired predictions and counts are meaningful only for co-eligible records.
    matched = observed[observed.accepted_default & observed.accepted_full_ad]
    matched.groupby(['method', 'decision_default', 'decision_full_ad']).size().to_csv(
        OUT/'paired_decisions.csv', header=['n'])
    # Alternate #202 run recovers the original draw IDs from all 16 prefix shards.
    parts = sorted(Path('prefix').rglob('prefix-*.csv.gz'))
    assert len(parts) == 16
    before = pd.concat([read(p) for p in parts], ignore_index=True)
    after = read('fresh/prefix413.csv.gz')
    ids = ['id', 'seed', 'rep']
    for d in (before, after):
        assert d.id.nunique() == 884 and d.rep.between(0, 7).all()
        assert d.groupby(ids).sample_sha256.nunique().eq(1).all()
        assert not d.duplicated(ids + ['method']).any()
    samples = ids + ['sample_sha256']
    keys = pair(before[samples].drop_duplicates(), after[samples].drop_duplicates(), ids)
    assert len(keys) == 7072 and keys.paired.eq('both').all()
    keys['exact'] = keys.sample_sha256_default.eq(keys.sample_sha256_full_ad)
    keys.to_csv(OUT/'sample_hashes.csv', index=False)
    print('Bit-identical archived spectra', keys.exact.sum(), '/', len(keys))
    # Floating-point resampling may differ across machines. Keep any such
    # records as same-seed comparisons, distinct from digest-matched pairs.
    # The runner enforces a single digest for all methods within a run.
    prefix = pair(before, after, ids + ['method']).merge(
        keys[ids + ['exact']], on=ids, how='left', validate='m:1')
    checks = ['status', 'alpha', 'ks', 'k_test', 'cutoff']
    changes(prefix, checks)
    prefix.to_csv(OUT/'prefix_paired.csv.gz', index=False)
    count = prefix.groupby(['method', 'paired', 'exact'], observed=True).size()
    count.to_csv(OUT/'prefix_pairs.csv', header=['n'])
    print('Verified 7,072 shared draw IDs and audited spectrum hashes')
    print(count)
    same = prefix[prefix.paired.eq('both')].groupby(['method', 'exact'])[[f+'_changed' for f in checks]].sum()
    same.to_csv(OUT/'prefix_changes.csv')
    print(same.to_string())
    vgg_old, vgg_new = [read(Path(root)/'vgg_sensitivity.csv') for root in ('frozen', 'fresh')]
    vgg = pair(vgg_old, vgg_new, ['id', 'method', 'statistic'])
    assert len(vgg) == 72 and vgg.paired.eq('both').all()
    assert vgg.requested_default.eq(2520).all() and vgg.requested_full_ad.eq(2520).all()
    changes(vgg, ['alpha', 'ks', 'valid', 'exceed', 'decision'])
    vgg.to_csv(OUT/'sensitivity_paired.csv', index=False)
    print('Compared the historical MLE and Slope-MP sensitivity over 24 panels × 2,520 draws')
    # Numerics can vary across CPUs. Preserve every difference for human review.
    # Check Thamm MLE on bit-identical samples separately from same-seed replay.
    mle = prefix[prefix.method.eq('Thamm_MLE')]
    assert len(mle) == 7072 and mle.paired.eq('both').all()
    assert not mle.loc[mle.exact, [f+'_changed' for f in checks]].any().any()


if __name__ == '__main__':
    compare()
