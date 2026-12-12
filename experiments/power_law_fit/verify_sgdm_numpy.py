"""Independent validation-only smoke test of the frozen 4-block Shakespeare GPT.

Download sgdm-five, GitHub Actions run 48641625757, artifact 16453657998.
OPENBLAS_NUM_THREADS=1 python verify_sgdm_numpy.py sgdm-five.zip output.csv

Check every archived validation loss. On each final checkpoint modify only L2 Q
at two reference ranks. Neither rank uses the result of the intervention.
The full paired sweep separately tests all 109 choices on all three splits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import io
import json
import zipfile

import numpy as np
from scipy.special import logsumexp, ndtr, softmax
from pilot import ww_reference

ARCHIVE_SHA = '7db337836f737f08d5b1c13ccd35e766062385d0f9bc5803fee827317683bb93'
VALIDATION_SHA = '82bbf2bbaf78a5fe30d5a6fb03934bcc547f05ac5b80b9169fc2a657e7322a0f'
STEPS = {'initial': 0, 'early': 2000, 'final': 20000}


def forward(state, ids):
    batch, length = ids.shape

    def norm(x, name):
        a = x - x.mean(axis=-1, keepdims=True)
        return a / np.sqrt((a*a).mean(axis=-1, keepdims=True) + 1e-5) * state[name+'.weight']

    x = state['transformer.wte.weight'][ids] + state['transformer.wpe.weight'][:length]
    mask = np.triu(np.ones((length, length), bool), 1)
    for i in range(4):
        def linear(x, name):
            return x @ state[root + name + '.weight'].T

        root = f'transformer.h.{i}.'
        z = linear(norm(x, root+'ln_1'), 'attn.c_attn')
        q, k, v = [a.reshape(batch, length, 4, 32).transpose(0, 2, 1, 3)
                   for a in np.split(z, 3, axis=-1)]
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(32**(-.5))
        scores[:, :, mask] = -np.inf
        att = (softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(batch, length, 128)
        x = x + linear(att, 'attn.c_proj')
        z = linear(norm(x, root+'ln_2'), 'mlp.c_fc')
        x = x + linear(z * ndtr(z), 'mlp.c_proj')
    return norm(x, 'transformer.ln_f') @ state['lm_head.weight'].T


def evaluate(state, tokens):
    count, nll, correct = len(tokens)-1, 0., 0
    for start in range(0, count, 12*64):
        length = min(count-start, 12*64)
        end = start + (length // 64)*64
        for a, b, width in [(start, end, 64), (end, start+length, length % 64)]:
            if not width:
                continue
            preds = forward(state, tokens[a:b].reshape(-1, width)).reshape(-1, 65)
            y = tokens[a+1:b+1]
            nll += (logsumexp(preds, axis=-1) - preds[np.arange(b-a), y]).sum(dtype=float)
            correct += np.count_nonzero(preds.argmax(axis=1) == y)
    return dict(nll=nll/count, correct=correct, targets=count, accuracy=correct/count)


def replay(args):
    path, seed, stage = args
    with zipfile.ZipFile(path) as archive:
        def raw(name):
            return archive.read(f'seed_{seed}/' + name)
        with np.load(io.BytesIO(raw(stage+'.npz')), allow_pickle=False) as f:
            state = dict(f)
        y = np.load(io.BytesIO(raw('validation.npy')), allow_pickle=False)
        recorded = json.loads(raw('checks.json'))[stage]['recorded']
    if sha256(y.astype(np.uint8).tobytes()).hexdigest() != VALIDATION_SHA:
        raise ValueError('Validation checksum mismatch')
    baseline = evaluate(state, y)
    error = abs(baseline['nll'] - recorded)
    if not error < 1e-5:
        raise ValueError((seed, stage, recorded, baseline))
    row = dict(seed=seed, step=STEPS[stage], archived_nll=recorded, abs_error=error, **baseline)
    if stage == 'final':
        packed = state['transformer.h.2.attn.c_attn.weight']
        u, s, vt = np.linalg.svd(packed[:128].astype(float), full_matrices=False)
        lam = s**2
        ref = ww_reference(lam)
        k = ref['k']
        sums = np.cumsum(np.log(lam/lam.mean()))
        j = np.flatnonzero((sums[:-1] >= 0) & (sums[1:] < 0))[0]
        rank = j+1 if abs(sums[j]) <= abs(sums[j+1]) else j+2
        row.update(matrix='L2 Q', mle_alpha=ref['alpha'], mle_rank=k, erg_rank_fixed=rank,
                   erg_gap_fixed=rank-k, mle_trace_log_per_retained_fixed=sums[k-1]/k)
        for label, r in [('mle', k), ('erg', rank)]:
            packed[:128] = (u[:, :r] * s[:r]) @ vt[:r]
            score = evaluate(state, y)
            row[label+'_accuracy'] = score['accuracy']
            row[label+'_correct'] = score['correct']
            row[label+'_nll_delta'] = score['nll'] - baseline['nll']
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('out')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with open(args.archive, 'rb') as f:
        if sha256(f.read()).hexdigest() != ARCHIVE_SHA:
            raise ValueError('Expected the original sgdm-five artifact')
    tasks = [(args.archive, seed, stage) for stage in STEPS for seed in range(1340, 1345)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(replay, tasks))
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Validated', len(rows), 'maximum absolute NLL discrepancy', max(r['abs_error'] for r in rows))
