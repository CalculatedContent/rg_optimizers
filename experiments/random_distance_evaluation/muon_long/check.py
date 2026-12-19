"""Smoke tests before any source downloads."""
import json
import numpy as np
import pandas as pd

from prepare import HERE, SOURCES, ROLES, block_hash, inventory, matrices, select, verify_table
from run import analyze, bench, lookup


def check():
    verify_table()
    assert bench.weightwatcher.__version__ == '0.9.3'
    cat = pd.read_csv(HERE / 'catalog.csv')
    assert len(cat) == len(inventory()) == 423
    assert cat.groupby('panel').size().to_dict() == {'grid': 130, 'long': 293}
    assert cat.groupby('arm').size().to_dict() == {k: s['n_steps'] for k, s in SOURCES.items()}
    assert cat.blocks_sha256.nunique() == 423 and cat.previous_control.sum() == 4
    assert cat.groupby('arm')[['is_best', 'is_final']].sum().eq(1).all().all()
    assert cat.val_ppl.isna().sum() == 4 and cat.loc[cat.val_ppl.isna(), 'is_final'].all()
    assert cat.near_best.eq(cat.val_ppl <= 1.05 * cat.best_ppl).all()
    assert cat.late.eq(cat.step * 10 >= cat.final_step * 9).all()

    def history(steps, target):
        return [dict(step=t, validation=dict(perplexity=4 + abs(t - target)/50000)) for t in steps]

    spec = dict(n_saved=3, panel='long', best_step=13000, best_ppl=4,
                final_step=21000, n_steps=4)
    records = list(select('test', spec, [0, 10000, 20000],
                          history([0, 10000, 13000, 20000], 13000)))
    assert [r['step'] for r in records] == [10000, 13000, 20000, 21000]
    assert records[-1]['val_ppl'] is None and not records[-1]['near_best']
    spec.update(panel='grid', final_step=20000, n_saved=41, n_steps=13)
    steps = list(range(0, 20001, 500))
    trial = list(select('test', spec, steps, history(steps, 13000)))
    assert [r['step'] for r in trial] == list(range(10000, 16000, 500)) + [20000]

    state = {}
    for b in range(4):
        for key, shape in [('attn.c_attn', (384, 128)), ('attn.c_proj', (128, 128)),
                           ('mlp.c_fc', (512, 128)), ('mlp.c_proj', (128, 512))]:
            state[f'transformer.h.{b}.{key}.weight'] = np.arange(np.prod(shape), dtype='<f4').reshape(shape)
    group = list(matrices(state))
    assert len(group) == 28 and tuple(r for _, r, _ in group[:7]) == ROLES
    assert np.array_equal(np.vstack([r[2] for r in group[:3]]), group[6][2])
    digest = block_hash(group)
    group[1][2][0, 0] += 1
    assert block_hash(group) != digest
    assert lookup(128, 128, 10.)[0] is None
    w, _ = bench.make_matrix(128, 128, 2.5, 'mixture', 32104)
    r = analyze(({}, 0, 'Q', w.astype('<f4')))
    assert r['grid_candidates'] == 13300 and np.isfinite(r['grid_alpha'])
    assert r['mle'] is not None and len(json.loads(r['distances'])) == 12
    assert r['distance'] == json.loads(r['distances'])[0]
    print('Passed inventory, selection, matrix, abstention and full AD checks')


if __name__ == '__main__':
    check()
