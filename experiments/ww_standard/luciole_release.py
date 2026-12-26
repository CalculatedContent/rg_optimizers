"""Frozen phase/step coverage and SHA256 reconciliation for all Luciole snapshots."""
import csv
import re
from pathlib import Path

# Phase tag, ending cumulative step of previous phase, training context, RoPE, released steps.
PHASES = (
    ("phase1", 0, 4096, 10000, [1, *range(1000, 5001, 1000), *range(10000, 30001, 5000),
                                  *range(40000, 710001, 10000), 715787]),
    ("phase2", 715787, 4096, 10000, [*range(10000, 350001, 10000), 358931]),
    ("phase3-annealing", 1074718, 4096, 10000, [*range(10000, 110001, 10000), 118238]),
    ("phase4-context-extension-32k", 1192956, 32768, 500000, [3000, 5960]),
    ("phase5-context-extension-131k", 1198916, 131072, 2000000, [3000, 5960]),
)
EXPECTED = {f'{name}-step{i:07d}': (offset+i, length, theta)
            for name, offset, length, theta, steps in PHASES for i in steps}
HEX = re.compile('[a-f0-9]{64}')


def inputs():
    with Path('luciole_all_sources.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 132 or [r['tag'] for r in rows] != list(EXPECTED):
        raise ValueError('Unexpected published step list or order')
    for r in rows:
        step, length, theta = EXPECTED[r['tag']]
        if (int(r['step']) != step or int(r['tokens']) != step*4194304 or
                int(r['train_context']) != length or int(r['rope_theta']) != theta or
                r['context'] != '256' or r['repo'] != 'OpenLLM-France/Luciole-1B-Base' or
                not HEX.fullmatch(r['config_pin'])):
            raise ValueError('Unexpected source row '+r['tag'])
    return rows


def resolve(rows, pins):
    if len(pins) != 132 or [p[0] for p in pins] != list(EXPECTED) or [r['tag'] for r in rows] != list(EXPECTED):
        raise ValueError('Missing, reordered or duplicate source')
    if (len({p[1] for p in pins}) != 1 or len({p[2] for p in pins}) != 132 or
            not all(HEX.fullmatch(tok) and HEX.fullmatch(w) for _, tok,w in pins)):
        raise ValueError('Expected a shared tokenizer and 132 distinct weight hashes')
    return [dict(row,sha=w[:40],tokenizer_pin=tok,weights_pin=w)
            for row, (_, tok, w) in zip(rows, pins, strict=True)]


def save(rows, path):
    with Path(path).open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
