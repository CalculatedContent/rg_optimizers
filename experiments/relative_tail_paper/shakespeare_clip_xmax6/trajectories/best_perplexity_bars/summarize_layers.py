"""Compare raw and strict-six matrix fits at minimum five-seed mean perplexity."""
import argparse
import csv
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

SEEDS = set(range(1340, 1345))


def label(name):
    if name == 'transformer.wte.weight':
        return 'Token / output embedding'
    if name == 'transformer.wpe.weight':
        return 'Position embedding'
    _, _, block, module, matrix, _ = name.split('.')
    kind = {('attn','c_attn'):'QKV', ('attn','c_proj'):'attention output',
            ('mlp','c_fc'):'MLP expansion', ('mlp','c_proj'):'MLP output'}[module,matrix]
    return f'Block {int(block)+1} {kind}'


def load(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def summarize(source):
    group = defaultdict(list)
    for row in load(source/'summary.csv'):
        if row['mode'] == 'off':
            group[row['arm']].append((float(row['test_ppl']), int(row['step'])))
    best = {arm:min(candidates)[1] for arm,candidates in group.items()}
    if best != {'sgdm':33000,'native':20000,'modified':20000}:
        raise ValueError(f'Unexpected checkpoint selection: {best}')
    fits = defaultdict(dict)
    for row in load(source/'layer_fits.csv'):
        arm, seed, step, layer, mode = row['arm'], int(row['seed']), int(row['step']), row['layer'], row['mode']
        if step == best[arm] and mode in ('off','strict_six'):
            key = arm, layer
            if (seed,mode) in fits[key] or row['status'] != 'success':
                raise ValueError(f'Duplicate or failed fit for {key}, {seed}, {mode}')
            fits[key][seed,mode] = row
    out=[]
    if len(fits)!=54:
        raise ValueError('Expected 18 matrix identities in each of three arms')
    for (arm,layer), values in sorted(fits.items()):
        expected={(seed,mode) for seed in SEEDS for mode in ('off','strict_six')}
        if values.keys()!=expected:
            raise ValueError(f'Incomplete fit pairing for {arm}, {layer}')
        raw=[values[seed,'off'] for seed in sorted(SEEDS)]
        clipped=[values[seed,'strict_six'] for seed in sorted(SEEDS)]
        removed=[int(c['actual_removed']) for c in clipped]
        if any(n<0 or n>6 for n in removed):
            raise ValueError('Strict-six fit exceeded removal cap')
        row=dict(arm=arm, step=best[arm], layer=layer, layer_label=label(layer),
                 n_seeds=len(SEEDS), n_changed=sum(n>0 for n in removed))
        for metric in ('alpha','D'):
            x=[float(r[metric]) for r in raw]
            y=[float(c[metric]) for c in clipped]
            d=[after-before for before,after in zip(x,y)]
            if any(delta!=0 for delta,n in zip(d,removed) if n==0):
                raise ValueError(f'Unchanged fit has nonzero {metric} shift')
            if metric=='alpha' and any(not isclose(float(c['raw_alpha']),a,rel_tol=1e-11) for a,c in zip(x,clipped)):
                raise ValueError('Clipped fit did not start at the raw exponent')
            for prefix,obs in [('raw',x),('clipped',y),('delta',d)]:
                row[f'{metric}_{prefix}_mean']=mean(obs)
                row[f'{metric}_{prefix}_sem']=stdev(obs)/sqrt(len(obs))
            row[f'n_{metric}_increased']=sum(v>0 for v in d)
            row[f'n_{metric}_decreased']=sum(v<0 for v in d)
        out.append(row)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Curve-study folder containing layer_fits.csv and summary.csv')
    p.add_argument('--output',type=Path,required=True,help='Path for layer_summary.csv')
    a=p.parse_args()
    rows=summarize(a.source)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows([{k:format(v,'.12g') if isinstance(v,float) else v for k,v in r.items()} for r in rows])


if __name__=='__main__':
    main()
