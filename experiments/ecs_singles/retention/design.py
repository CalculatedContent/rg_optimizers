"""Development-only design stage. No test inference or test labels."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, qr, solve
from scipy.special import log_softmax

from train import data, forward
from singles import Basis, Singles

RANKS = [(48, 32), (64, 48), (80, 64), (96, 80), (112, 88), (128, 96),
         (144, 104), (160, 112), (176, 120), (192, 124)]
HIGH = [(208, 144), (224, 176), (240, 208), (248, 232), (252, 248), (255, 254)]
ETAS = (0., .0001, .001, .003, .01, .03, .1, .3)
STEPS = (0, 1, 8, 24, 48, 80)
CHECKSUM = {'mnist': '3dedf1f981404a236f95c0caffcb675d04a665f9004762b6bd4dbabc30f2103b',
            'fashion': 'c5622506988feb48c982fe9b40f72bcc73b23e03546a8dd2cf7385c1562b0e8f'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pack(L, R):
    """Store basis rows and coefficients for other rows. Include uint8 permutation."""
    m, k = L.shape
    assert m == 256 and k < m
    ids = qr(L.T, pivoting=True, mode='economic')[2]
    base = L[ids[:k]]
    coef = solve(base.T, L[ids[k:]].T).T
    rows = base @ R
    ordering = np.argsort(ids).astype(np.uint8)
    np.testing.assert_allclose(np.vstack((rows, coef @ rows))[ordering], L @ R,
                               rtol=1e-9, atol=1e-10)
    return rows, coef, ordering


def sample_batches(train, calibration, dataset):
    """Fixed augmented development views, identical across ranks and layers."""
    rng = np.random.default_rng(413)
    x = np.concatenate([train[0], calibration[0]]).reshape(-1, 28, 28)
    y = np.concatenate([train[1], calibration[1]])
    radius = 2 if dataset == 'mnist' else 1
    for _ in range(max(STEPS)):
        ids = rng.integers(len(x), size=1536)
        batch = x[ids].copy()
        if dataset == 'fashion':
            flip = rng.random(len(ids)) < .5
            batch[flip] = batch[flip, :, ::-1]
        for part in np.split(batch, 12):
            dy, dx = rng.integers(-radius, radius + 1, size=2)
            shifted = np.roll(part, (dy, dx), axis=(1, 2))
            if dy: shifted[:, :dy if dy > 0 else 0] = 0
            if dy < 0: shifted[:, dy:] = 0
            if dx: shifted[:, :, :dx if dx > 0 else 0] = 0
            if dx < 0: shifted[:, :, dx:] = 0
            part[:] = shifted
        yield batch.reshape(len(ids), -1), y[ids]


def features(p, i, x):
    if i == 2:
        x = np.maximum(x @ p[0].T + p[1], 0)
    return x @ p[i].T


def response(p, i, y0, Q, labels):
    """Gradient of supervised CE w.r.t. the output projector, off-block only."""
    h = np.maximum((y0 @ Q) @ Q.T + p[i+1], 0)
    j = h if i == 2 else np.maximum(h @ p[2].T + p[3], 0)
    err = np.exp(log_softmax(j @ p[4].T + p[5], axis=1))
    err[np.arange(len(err)), labels] -= 1
    u = (err @ p[4]) * (j > 0)
    if i == 0:
        u = (u @ p[2]) * (h > 0)
    d = (u.T @ y0) / len(err)
    t = ((d + d.T) * 0.5) @ Q
    return t - Q @ (Q.T @ t)


def rotate(Q, B, radius):
    """Lowest eigenspace of -P + eta [(I-P)HP + PH(I-P)] in output space."""
    norm = np.linalg.norm(B)
    if norm < 1e-14:
        return Q
    P = Q @ Q.T
    cross = (radius/norm) * (B @ Q.T)
    return eigh(-P + cross + cross.T, driver='evd')[1][:, :Q.shape[1]]


def metrics(labels, logits, dense_labels):
    yhat = logits.argmax(1)
    return dict(errors=int((labels != yhat).sum()),
                changed=int((dense_labels != yhat).sum()),
                ce=float(-log_softmax(logits, axis=1)[np.arange(len(labels)), labels].mean()))


def design(root):
    dataset = root.name.split('-')[0]
    assert digest(root/'weights.npz') == CHECKSUM[dataset]
    with np.load(root/'weights.npz') as w:
        p = [w[f'arr_{i}'].astype(float) for i in range(6)]
    train, cal, val = data(dataset)
    x, y = val[0].astype(float), val[1]
    cal = cal[0].astype(float), cal[1]
    logits = forward(p, x)[2]
    dense = logits.argmax(1)
    ref = metrics(y, logits, dense)
    print('Dense validation', ref)
    fits = json.loads((Path(__file__).resolve().parents[1]/'results'/root.name/'fits.json').read_text())
    tail = tuple(fits[n]['posterior_k'] for n in ('FC1','FC2'))
    ranks = [tail] + RANKS
    factors, trials, best = {}, [], {}

    for i in (0, 2):
        j = i//2
        vv = x if not j else forward(p, x)[0]
        basis = Basis.decompose(p[i])
        M = np.zeros((256, 256))
        for part in np.array_split(train[0], 25):
            z = features(p, i, part)
            M += z.T @ z
        U = eigh(M, driver='evd')[1][:, ::-1]

        def offer(method, k, step, L, R):
            key = f'{method}_{j+1}_{k}_{step}'
            h = np.maximum((vv @ R.T) @ L.T + p[i+1], 0)
            if not j:
                h = np.maximum(h @ p[2].T + p[3], 0)
            m = metrics(y, h @ p[4].T + p[5], dense)
            trials.append(dict(key=key, layer=j+1, rank=k, method=method, step=step, **m))
            tag = (method, j, k)
            score = (m['errors'], m['ce'], step)
            if tag not in best or score < best[tag][0]:
                if tag in best:
                    del factors[best[tag][1]]
                best[tag] = (score, key)
                factors[key] = (L.copy(), R.copy())

        for k in sorted({r[j] for r in ranks}):
            op = Singles(basis, k, p, i, cal)
            for eta in ETAS:
                offer('original', k, eta, *basis.factors(op.solve('ccc', eta)))

        for k in sorted({r[j] for r in ranks + HIGH}):
            Q = U[:, :k]
            offer('moment', k, 0, Q, Q.T @ p[i])
        # Re-use the same cached development batches for every rank.
        active = {r[j]: U[:, :r[j]] for r in ranks}
        for k, Q in active.items():
            offer('updated', k, 0, Q, Q.T @ p[i])
        for step, (batch, labels) in enumerate(sample_batches(train, cal, dataset), 1):
            z = features(p, i, batch)
            radius = .015 + .125 * .5 * (1 + np.cos(np.pi*(step-1)/max(STEPS)))
            for k, Q in active.items():
                active[k] = q = rotate(Q, response(p, i, z, Q, labels), radius)
                if step in STEPS:
                    offer('updated', k, step, q, q.T @ p[i])
            if step in STEPS:
                print('FC', j+1, 'step', step, 'min validation errors',
                      min(best['updated', j, k][0][0] for k in active))
    write_rows(root/'layers.csv', trials)
    pairs = []
    for method in ('original', 'moment', 'updated'):
        for k1,k2 in (ranks + HIGH if method == 'moment' else ranks):
            a,b = (best[method,j,k][1] for j,k in enumerate((k1,k2)))
            h = x
            for i,key in enumerate((a,b)):
                L,R = factors[key]
                h = np.maximum((h @ R.T) @ L.T + p[2*i+1], 0)
            stats = metrics(y,h @ p[4].T+p[5],dense)
            # Counts include 512 bytes of row indices at 8 bytes per dense scalar.
            n = k1*(1040-k1) + k2*(512-k2) + 3082
            pairs.append(dict(method=method, rank1=k1, rank2=k2, fc1=a, fc2=b,
                              params=n, bytes=8*n+512, **stats))
    write_rows(root/'pairs.csv', pairs)

    def smallest(options):
        ok = [m for m in options if m['errors'] <= ref['errors']]
        if ok:
            return min(ok, key=lambda m:(m['bytes'],m['ce']))
        return min(options, key=lambda m:(m['errors'],m['ce']))

    choices = {}
    for name in ('original','moment','updated'):
        pool = [m for m in pairs if m['method']==name]
        choices[name] = smallest(pool)
    choices['lowest_error'] = min(pairs, key=lambda m:(m['errors'],m['ce'],m['bytes']))
    choices['smallest'] = smallest(pairs)
    faithful = [m for m in pairs if m['method']=='moment' and m['changed']==0]
    choices['agreement'] = min(faithful or pairs, key=lambda m:(m['changed'],m['bytes']))
    choices['updated_tail'] = next(m for m in pairs if m['method']=='updated')
    archive = {f'p{i}':p[i] for i in (1,3,4,5)}
    for name,m in choices.items():
        print(name,m)
        for key in (m['fc1'], m['fc2']):
            for tag, value in zip(('rows','coef','order'),pack(*factors[key])):
                archive[key+'_'+tag] = value
    np.savez(root/'packed.npz', **archive)
    (root/'decision.json').write_text(json.dumps(dict(dataset=dataset, seed=1, dense=ref,
            choices=choices, dense_sha256=digest(root/'weights.npz'),
            packed_sha256=digest(root/'packed.npz')), indent=2)+'\n')


if __name__ == '__main__':
    design(Path(sys.argv[1]))
