"""Merge validated campaign shards without loading full fit tables into RAM.

Usage: python merged_summary.py inputs results
Input directories contain fits.jsonl.gz, one file per validated shard. The
upstream validation step owns uniqueness and expected matrix/method counts.
Only status=ok fits contribute finite metrics. Keep every original real row,
including failures, for further analysis. Memory grows by eight bytes per
finite reported value plus container overhead, not by the size of every row.
"""
import argparse
from array import array
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


REAL_KEYS = ('cohort', 'control', 'method', 'omit_top')
SYN_KEYS = ('split', 'case', 'truth_alpha', 'truth_population_alpha',
            'truth_signal_alpha', 'method', 'omit_top')
COVER_KEYS = ('cohort', 'matrix_id', 'control', 'omit_top')
COMMON = (
    'alpha_esd', 'alpha_population', 'selected_rank', 'tail_fraction',
    'energy_tail_fraction', 'bulk_hard_ks', 'bulk_hard_cvm',
    'tail_candidate_pareto_ks', 'tail_iid_fixed_cutoff_p',
    'erg_rank_fixed', 'erg_gap_fixed', 'erg_abs_gap_fixed', 'erg_exact_match',
    'trace_log_fixed', 'trace_log_per_retained_fixed', 'energy_rg_slope_residual',
)
SYN_METRICS = COMMON + (
    'alpha_abs_error', 'paired_mle_error_delta', 'population_alpha_abs_error',
    'tail_f1', 'rank_abs_error',
)
SPLIT_DELTAS = tuple(f'{split}_{score}_delta'
                     for split in ('train', 'validation', 'test')
                     for score in ('accuracy', 'nll', 'ppl'))
REAL_METRICS = COMMON + (
    'shuffle_tail_rank_p', 'shuffle_successes', 'randomized_mp_ks_mean',
    'functional_rank', 'functional_energy_fraction',
) + SPLIT_DELTAS + tuple(prefix + m for prefix in ('retain_top_', 'rank_minus_', 'rank_plus_')
                         for m in SPLIT_DELTAS if m.startswith(('validation_', 'test_')))
COUNTS = ('rows', 'fit_ok', 'fit_error', 'erg_observed', 'erg_exact',
          'functional_ok', 'functional_error', 'functional_unsupported')
LEAD = ('cohort', 'matrix_id', 'checkpoint', 'matrix', 'control',
        'method', 'omit_top', 'status', 'functional_status',
        'alpha_esd', 'selected_rank', 'erg_gap_fixed')


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def count(counter, ok, status, functional, gap):
    counter['rows'] += 1
    if ok:
        counter['fit_ok'] += 1
        if finite(gap):
            counter['erg_observed'] += 1
            if gap == 0:
                counter['erg_exact'] += 1
    elif status == 'error':
        counter['fit_error'] += 1
    if functional == 'ok':
        counter['functional_ok'] += 1
    elif functional == 'error':
        counter['functional_error'] += 1
    elif functional == 'unsupported_or_unresolved':
        counter['functional_unsupported'] += 1


def write_summary(path, keys, metrics, groups):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([*keys, *COUNTS,
                         *(name + '_' + stat for name in metrics
                           for stat in ('count', 'mean', 'median'))])
        for key in sorted(groups, key=str):
            counts, samples = groups[key]
            record = [*key, *(counts[k] for k in COUNTS)]
            for name in metrics:
                v = samples.get(name)
                if v:
                    record.extend((len(v), math.fsum(x / len(v) for x in v), median(v)))
                else:
                    record.extend((0, None, None))
            writer.writerow(record)


def write_originals(spool, fields, path):
    header = [k for k in LEAD if k in fields] + sorted(fields.difference(LEAD))
    with gzip.open(spool, 'rb') as raw, gzip.open(
            path, 'wt', encoding='utf-8', newline='', compresslevel=2) as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for line in raw:
            row = json.loads(line)
            for k, value in row.items():
                if isinstance(value, (list, dict)):
                    row[k] = json.dumps(value, separators=(',', ':'))
            writer.writerow(row)


def merge(source, out):
    paths = sorted(source.rglob('fits.jsonl.gz'))
    if not paths:
        raise RuntimeError(f'No fits.jsonl.gz under {source}')
    out.mkdir(parents=True, exist_ok=True)
    groups = {name: defaultdict(lambda: (Counter(), defaultdict(lambda: array('d'))))
              for name in ('real', 'synthetic')}
    fields, matrix_ids = set(), defaultdict(set)
    coverage, statuses, totals = defaultdict(Counter), Counter(), Counter()
    with TemporaryDirectory(dir=out) as tmp:
        spool = Path(tmp) / 'originals.jsonl.gz'
        with gzip.open(spool, 'wb', compresslevel=1) as original:
            for i, path in enumerate(paths, 1):
                with gzip.open(path, 'rb') as src:
                    for line_no, line in enumerate(src, 1):
                        if not line.strip():
                            continue
                        try:
                            r = json.loads(line)
                            cohort, mid, control = r['cohort'], r['matrix_id'], r['control']
                            method, omit, status = r['method'], r['omit_top'], r['status']
                        except (ValueError, KeyError, TypeError) as exc:
                            raise ValueError(f'{path} line {line_no}: invalid fit') from exc
                        syn = cohort == 'synthetic'
                        if syn:
                            key = tuple(r.get(k) for k in SYN_KEYS)
                            kind, metrics = 'synthetic', SYN_METRICS
                        else:
                            key = (cohort, control, method, omit)
                            kind, metrics = 'real', REAL_METRICS
                            if control == 'original':
                                fields.update(r)
                                original.write(line if line.endswith(b'\n') else line + b'\n')
                        matrix_ids[cohort].add(mid)
                        totals[(kind, control)] += 1
                        functional = r.get('functional_status', 'not_applicable')
                        statuses[(cohort, control, method, omit, status, functional)] += 1
                        gap = r.get('erg_gap_fixed')
                        ok = status == 'ok'
                        counts, samples = groups[kind][key]
                        count(counts, ok, status, functional, gap)
                        count(coverage[cohort, mid, control, omit], ok, status, functional, gap)
                        if not ok:
                            continue
                        if finite(gap):
                            r['erg_exact_match'] = int(gap == 0)
                        for name in metrics:
                            value = r.get(name)
                            if finite(value):
                                samples[name].append(value)
                if i % 10 == 0 or i == len(paths):
                    print(f'{i}/{len(paths)} shards, {sum(totals.values())} rows', flush=True)
        if not totals:
            raise RuntimeError('No rows in input shards')
        if fields:
            write_originals(spool, fields, out / 'real_original_fits.csv.gz')
    write_summary(out / 'real_method_summary.csv', REAL_KEYS, REAL_METRICS, groups['real'])
    write_summary(out / 'synthetic_method_summary.csv', SYN_KEYS, SYN_METRICS, groups['synthetic'])
    with (out / 'coverage.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([*COVER_KEYS, *COUNTS])
        for k, c in sorted(coverage.items()):
            writer.writerow([*k, *(c[name] for name in COUNTS)])
    with (out / 'status_counts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([*REAL_KEYS, 'status', 'functional_status', 'rows'])
        for k, n in sorted(statuses.items(), key=lambda item: str(item[0])):
            writer.writerow([*k, n])
    manifest = dict(
        shards=len(paths), rows=sum(totals.values()),
        rows_by_control={f'{kind}/{control}': n for (kind, control), n in sorted(totals.items())},
        matrices_by_cohort={c: len(ids) for c, ids in sorted(matrix_ids.items())},
        interpretation=[
            'Each metric uses finite values from status=ok fits. Missing observations have count zero.',
            'Counts include unresolved and failed rows. See status_counts.csv for all outcomes.',
            'ERG exact means erg_gap_fixed equals zero where the crossing exists.',
            'Functional deltas are intervention minus baseline. Accuracy is a fraction.',
            'Synthetic ESD, population and additive signal truth use separate columns.',
            'Averages weight rows equally, pooling shapes within each synthetic group.',
            'Original real rows include unresolved fits. Shuffled controls remain in the input shards.',
        ])
    (out / 'summary_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, sort_keys=True), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    merge(args.source, args.output)
