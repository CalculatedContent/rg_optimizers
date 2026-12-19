"""Read verified local copies of the Shakespeare Muon archives."""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SOURCES = json.loads((HERE / 'sources.json').read_text())
TABLE = HERE.parent / 'lookup' / 'out' / 'forward.csv'
TABLE_SHA = '4af2e9fdc3cece7e47adcd93831fbfa32a7c16defbffd07c37e5fb99e0137af3'
ROLES = ('Q', 'K', 'V', 'O', 'up', 'down', 'QKV')
PREVIOUS = (5000, 20000, 100000, 540000)


def require(test, msg):
    if not test:
        raise ValueError(msg)


def inventory():
    with (HERE / 'catalog.csv').open() as f:
        return {(r['arm'], int(r['step'])): r['blocks_sha256'] for r in csv.DictReader(f)}


def block_hash(group):
    # Canonical block order, then Q K V O up down, excluding the redundant packed view.
    text = ''.join(hashlib.sha256(w.tobytes(order='C')).hexdigest()
                   for _, role, w in group if role != 'QKV')
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def verify_table():
    require(hashlib.sha256(TABLE.read_bytes()).hexdigest() == TABLE_SHA, 'Lookup table drift')


def unpack(z, name):
    import torch
    extra = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(extra if name.endswith('last.pt') else []):
        return torch.load(io.BytesIO(z.read(name)), map_location='cpu', weights_only=True)


def matrices(state):
    for b in range(4):
        def matrix(key, shape):
            t = state[f'transformer.h.{b}.{key}.weight']
            w = t if isinstance(t, np.ndarray) else t.detach().numpy()
            require(w.shape == shape and w.dtype == np.float32 and np.isfinite(w).all(),
                    f'Invalid block {b} {key}')
            return np.ascontiguousarray(w, dtype='<f4')
        packed = matrix('attn.c_attn', (384, 128))
        weights = [*np.split(packed, 3, axis=0), matrix('attn.c_proj', (128, 128)),
                   matrix('mlp.c_fc', (512, 128)), matrix('mlp.c_proj', (128, 512)), packed]
        for role, w in zip(ROLES, weights, strict=True):
            yield b, role, w


def select(arm, spec, saved, history):
    ppl = {int(r['step']): float(r['validation']['perplexity']) for r in history}
    require(len(ppl) == len(history) and all(math.isfinite(v) and v > 0 for v in ppl.values()),
            'Repeated step or invalid validation perplexity')
    best = min(ppl, key=lambda s: (ppl[s], s))
    end = spec['final_step']
    require(0 < best < end and best == spec['best_step'] and max(ppl) <= end and
            math.isclose(ppl[best], spec['best_ppl'], rel_tol=1e-9), 'Minimum changed')
    require(len(saved) == spec['n_saved'] and 0 in saved and set(saved) <= ppl.keys(),
            'Inconsistent archive inventory')
    if spec['panel'] == 'long':
        steps = set(saved).union([best, end]) - {0}
    else:
        require(set(saved) == set(range(0, 20001, 500)) and end == 20000, 'Incomplete trial')
        close = sorted((s for s in saved if 0 < s < end), key=lambda s: (abs(s - best), s))
        steps = set(close[:12]) | {end}
    require(len(steps) == spec['n_steps'] and {best, end} <= steps, 'Missing endpoint')
    for step in sorted(steps):
        yield dict(panel=spec['panel'], arm=arm, seed=1340, step=step,
                   best_step=best, final_step=end, best_ppl=ppl[best], val_ppl=ppl.get(step),
                   last_eval_step=max(ppl), last_eval_ppl=ppl[max(ppl)],
                   is_best=step == best, is_final=step == end,
                   near_best=step in ppl and ppl[step] <= 1.05 * ppl[best],
                   late=step * 10 >= 9 * end,
                   previous_control=arm == 'control' and step in PREVIOUS)


def verified(cache, ref):
    from prepare_real import archive
    return archive(cache, ref['id'], ref['sha256'])


def checkpoints(arm, cache):
    spec = SOURCES[arm]
    expected = inventory()
    cache.mkdir(exist_ok=True, parents=True)
    with verified(cache, spec['weights']) as z:
        saved = {int(ma[1]): name for name in z.namelist()
                 if (ma := re.fullmatch(r'weights/step_(\d+)\.pt', name))}
        long = spec['panel'] == 'long'
        if long:
            status = json.loads(z.read('status.json'))
            history = json.loads(z.read('history.json'))
            restart = unpack(z, 'muon/seed_1340/last.pt')
            progress = restart['progress']
            require(status['config'] == arm and
                    status['step'] == progress['step'] == spec['final_step'] and
                    status['best_step'] == progress['best_step'] == spec['best_step'],
                    'Restart disagrees with the run log')
        else:
            with verified(cache, spec['diagnostics']) as diag:
                result = json.loads(diag.read('muon/seed_1340/result.json'))
            require(result['completed'] and result['seed'] == 1340 and
                    result['endpoint']['step'] == spec['final_step'], 'Incomplete grid run')
            history = result['history']
        for meta in select(arm, spec, saved, history):
            step = meta['step']
            if long and meta['is_best']:
                state = progress['best_state']
                origin = 'last.pt/progress/best_state'
                if step in saved:
                    other = unpack(z, saved[step])
                    require(all(np.array_equal(a[2], b[2]) for a, b in
                                zip(matrices(state), matrices(other), strict=True)),
                            'Stored and restart minimum differ')
            elif long and meta['is_final']:
                state, origin = restart['model'], 'last.pt/model'
            else:
                state, origin = unpack(z, saved[step]), saved[step]
            group = list(matrices(state))
            require(block_hash(group) == expected[arm, step], f'Weight mismatch {arm} {step}')
            yield {**meta, 'origin': origin, 'artifact': spec['weights']['id']}, group
