"""Summarize strict-six refits accepted below raw alpha six at 20k, by matrix.

Each before/after mean uses the same listed seed IDs and equal weights.
The two k columns use the number of eigenvalues retained in each fitted tail.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / 'results'
SEEDS = set(range(1340, 1345))
TYPES = {'attn.c_attn': 'QKV', 'attn.c_proj': 'attention output',
         'mlp.c_fc': 'MLP expansion', 'mlp.c_proj': 'MLP output'}


def label(layer):
    if layer == 'transformer.wpe.weight':
        return 'Position embedding'
    if layer == 'transformer.wte.weight':
        return 'Token / output embedding'
    _, _, block, module, matrix, _ = layer.split('.')
    return f'Block {int(block) + 1} {TYPES[module + "." + matrix]}'


def summarize(source):
    baseline, clipped = {}, {}
    with source.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['arm'] != 'modified' or int(row['step']) != 20000:
                continue
            if row['mode'] not in ('off', 'strict_six'):
                continue
            key = row['layer'], int(row['seed'])
            target = baseline if row['mode'] == 'off' else clipped
            if key in target:
                raise ValueError(f'Duplicate {row["mode"]} fit for {key}')
            target[key] = row
    if len(baseline) != 90 or baseline.keys() != clipped.keys():
        raise ValueError('Expected matching raw and strict-six fits for 18 matrices and five seeds')
    rows = []
    for layer in sorted({layer for layer, _ in baseline}):
        if {seed for name, seed in baseline if name == layer} != SEEDS:
            raise ValueError(f'Unexpected seed coverage for {layer}')
        eligible, accepted = [], []
        for seed in sorted(SEEDS):
            raw, fit = baseline[layer, seed], clipped[layer, seed]
            if not math.isclose(float(raw['alpha']), float(fit['raw_alpha']), rel_tol=1e-10):
                raise ValueError(f'Mismatched original exponent for {layer}, {seed}')
            removed = int(fit['actual_removed'])
            if not 0 <= removed <= 6 or int(fit['changed']) != int(removed > 0):
                raise ValueError(f'Inconsistent strict-six clipping count for {layer}, {seed}')
            if float(raw['alpha']) < 6:
                eligible.append(seed)
                if removed > 0:
                    accepted.append(seed)
        if not accepted:
            continue
        def avg(table, field):
            return format(mean(float(table[layer, seed][field]) for seed in accepted), '.10g')
        rows.append(dict(step=20000, layer=layer, label=label(layer), n_seeds=len(SEEDS),
                         n_raw_below6=len(eligible), n_accepted_below6=len(accepted),
                         accepted_seed_ids=' '.join(str(seed) for seed in accepted),
                         mean_original_alpha=avg(baseline, 'alpha'), mean_corrected_alpha=avg(clipped, 'alpha'),
                         mean_original_k=avg(baseline, 'k_retained'), mean_corrected_k=avg(clipped, 'k_retained'),
                         mean_original_D=avg(baseline, 'D'), mean_corrected_D=avg(clipped, 'D'),
                         n_D_increased=sum(float(clipped[layer, seed]['D']) > float(baseline[layer, seed]['D'])
                                           for seed in accepted)))
    if not rows:
        raise ValueError('No eligible strict-six corrections')
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, default=RESULTS / 'layer_fits.csv')
    cli.add_argument('--output', type=Path, default=RESULTS / 'modified_below6_by_layer.csv')
    args = cli.parse_args()
    rows = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
