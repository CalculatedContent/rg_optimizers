"""Exercise the shared evaluation path on every SGDM baseline before merging."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from functional_audit import evaluator
from pilot import weights, ww_reference


def main():
    root = Path('inputs')
    stages = ('initial', 'early', 'final')
    runs = [root / f'seed_{seed}' / f'{stage}.npz'
            for seed in range(1340, 1345) for stage in stages]
    args = SimpleNamespace(source=Path('frozen'), cohort='sgdm-five')
    with open('replay.jsonl', 'w') as output:
        for path in runs:
            ev = evaluator(args, path)  # checks the archived validation loss
            record = dict(checkpoint=str(path), baseline=ev.base)
            if path == root / 'seed_1344/final.npz':
                name = 'transformer.h.2.attn.c_attn.weight.Q'
                w = dict(weights(path))[name]
                u, s, v = np.linalg.svd(w.astype(float), full_matrices=False)
                apply = ev.intervention(name, w, u, s, v)
                full = apply(tuple(range(len(s))))
                ref = ww_reference(s*s)
                assert 0 < ref['k'] < len(s), ref
                truncated = apply(tuple(range(ref['k'])))
                for split in ('train', 'validation', 'test'):
                    assert abs(full[split+'_nll_delta']) < 1e-5, full
                    for metric in ('accuracy', 'ppl', 'nll'):
                        assert np.isfinite(truncated[split+'_'+metric]), truncated
                record.update(matrix=name, full=full, mle_reference=ref, truncated=truncated)
            line = json.dumps(record, allow_nan=False, default=lambda o: o.item())
            print(line, file=output, flush=True)
            print(line, flush=True)
    print('Verified all 15 baseline replays and L2 Q full/truncated interventions')


if __name__ == '__main__':
    main()
