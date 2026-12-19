"""Refuse incomplete results and render the two panels separately."""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import report
import trajectories
from prepare import HERE, SOURCES, TABLE, TABLE_SHA, ROLES, require, verify_table


def audit(d):
    cat = pd.read_csv(HERE / 'catalog.csv').drop(columns='blocks_sha256')
    require(set(d.arm) == set(SOURCES) and len(d) == len(cat) * 28 == 11844, 'Incomplete jobs')
    require(not d.duplicated(['arm', 'step', 'block', 'role']).any(), 'Duplicated row')
    require(set(d.role) == set(ROLES) and set(d.block) == set(range(4)), 'Unexpected block')
    require(d.groupby(['arm', 'step']).size().eq(28).all(), 'Missing block')
    idx = ['arm', 'step']
    got = d[list(cat.columns)].drop_duplicates()
    pd.testing.assert_frame_equal(got.sort_values(idx).reset_index(drop=True),
                                  cat.sort_values(idx).reset_index(drop=True),
                                  check_dtype=False, rtol=1e-10, atol=1e-10)
    require(d.weight_sha256.str.fullmatch('[a-f0-9]{64}').all(), 'Hash format')
    split = d[d.role != 'QKV']
    require(len(split) == split.weight_sha256.nunique() == 10152, 'Reused weights')
    require(split.groupby('panel').size().to_dict() == {'long': 7032, 'grid': 3120},
            'Panel size')
    require(split.previous_control.sum() == 96, 'Wrong overlap with original control')
    require(d.distance.between(0, 1).all() and d.distance12.between(0, 1).all(),
            'Invalid shuffle distance')
    for key in ('lookup', 'lookup12'):
        flag = d[key + '_flag']
        require(flag.isin(['unique', 'outside', 'ambiguous']).all() and
                flag.eq('unique').eq(d[key].notna()).all(), 'Invalid lookup policy')
    for key in ['slope', 'mle', 'silver']:
        require(d[key + '_status'].eq('ok').eq(d[key].notna()).all(), 'Invalid fit status ' + key)
    for key in ['slope', 'mle', 'silver', 'grid_alpha', 'lookup', 'lookup12']:
        require(np.isfinite(d[key].dropna()).all(), 'Nonfinite ' + key)
    require(d.grid_candidates.dropna().eq(13300).all(), 'Wrong AD grid')
    require(d.groupby('arm')[['grid_alpha', 'slope', 'mle']].count().gt(0).all().all(),
            'A reference method failed across a whole arm')
    require(d.silver.notna().any(), 'No valid Silverstein fits')
    return split


def supplementary(d, out):
    # Preserve the row denominator in each comparison. Never restrict to complete cases by default.
    counts = []
    for col in ['lookup_flag', 'lookup12_flag', 'slope_status', 'mle_status',
                'silver_status', 'grid_beats_null']:
        c = d.groupby(['panel', 'role', col], dropna=False).size().reset_index(name='n')
        counts.append(c.rename(columns={col: 'status'}).assign(diagnostic=col))
    pd.concat(counts, ignore_index=True).to_csv(out / 'diagnostics.csv', index=False)
    parts = []
    long = d[(d.panel == 'long') & (d.role != 'QKV')]
    for sample, a in [('new_checkpoints', long[~long.previous_control]),
                      ('complete_cases', long.dropna(subset=['lookup', *report.REFS]))]:
        if len(a):
            m = report._metrics(a)
            parts.append(m[m.basis.eq('all')].assign(sample=sample))
    pd.concat(parts, ignore_index=True).to_csv(out / 'sensitivity.csv', index=False)


def main(inputs, out):
    verify_table()
    require({f.stem for f in inputs.glob('*.csv')} == set(SOURCES), 'Missing or extra shards')
    out.mkdir(exist_ok=True, parents=True)
    env = out / 'environment'
    env.mkdir(exist_ok=True)
    frames = []
    for arm in SOURCES:
        d = pd.read_csv(inputs / (arm + '.csv'), dtype={'shuffle_seed': str})
        require(d.arm.eq(arm).all(), 'Mislabeled results')
        frames.append(d)
        shutil.copy(inputs / (arm + '-environment.txt'), env)
    rows = pd.concat(frames, ignore_index=True).sort_values(['panel', 'arm', 'step', 'block', 'role'])
    split = audit(rows)
    print(len(split), 'distinct split matrices verified')
    rows.to_csv(out / 'measurements.csv', index=False)
    report.make(rows, out)
    trajectories.make(rows, out)
    supplementary(rows, out)
    for src in [TABLE, HERE / 'catalog.csv', HERE / 'sources.json', HERE / 'README.md']:
        shutil.copy(src, out)
    meta = dict(commit=os.getenv('GITHUB_SHA'), run=os.getenv('GITHUB_RUN_ID'),
                attempt=os.getenv('GITHUB_RUN_ATTEMPT'), weightwatcher=os.getenv('WW'),
                forward_sha256=TABLE_SHA, distinct_split=len(split), prior_control=96,
                new_split=len(split) - 96)
    (out / 'provenance.json').write_text(json.dumps(meta, indent=2) + '\n')
    with (out / 'summary.md').open('a') as f:
        print('\n## Additional checks\n', file=f)
        print('Four control checkpoints (96 split matrices) also appear in the original lookup study. '
              'The other 10,056 split matrices extend that sample. The sensitivity table excludes '
              'the four checkpoints in one analysis and uses common valid fits in another. '
              'The trajectory plot shows measured validation perplexity and paired layer medians.', file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.inputs, args.out)
