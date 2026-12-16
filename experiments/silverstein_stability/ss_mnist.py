"""Digit MNIST, two independent AdamW runs. Includes first and last trained states.

The sample is fixed across seeds and layers. Every recorded epoch 1..120
is in the bundle for optional trajectory analysis. Epoch 0 was untrained.
To rebuild, download both GitHub Actions artifacts from RUN, save them as
ss_mnist_<artifact_id>.zip, then run 'python ss_mnist.py DIR OUTPUT.npz'.
The extractor reads squared singular values, never checkpoint pickles.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

RUN = 43872338938
SOURCES = {
    33001: (14229141136, '676733e2d52d8435f6808f80307d85f4e58d303e73ce776de3808904f080c9b7'),
    33002: (14229136194, '4d3b36b5e0d508921764f09e7976e350331ad56c6738ad19779466fb02b3bbad'),
}
DIMS = {'fc1': (256, 784), 'fc2': (256, 256), 'fc3': (10, 256)}
EPOCHS = (1, 5, 20, 60, 120)
ARCHIVE = 'ss_mnist.npz'
SHA256 = '97955fb297ea1d4c829480fd8cfc9b5001533ccf9cc28f078d1c2a3ab5f2246b'


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def iter_cases(dataset, cache, epochs=EPOCHS):
    """Yield the default panel, or pass epochs=range(1,121) for all trained states."""
    if dataset != 'mnist' or not set(epochs).issubset(range(1, 121)):
        raise ValueError((dataset, epochs))
    path = Path(cache) / ARCHIVE
    if not path.is_file():
        path = Path(__file__).with_name(ARCHIVE)
    if _sha(path) != SHA256:
        raise ValueError(f'Unexpected MNIST digest: {path}')
    with np.load(path, allow_pickle=False) as data:
        for seed, (artifact, sha) in SOURCES.items():
            hashes = data[f'{seed}_hashes']
            source = f'https://github.com/CalculatedContent/rg_optimizers/actions/runs/{RUN}/artifacts/{artifact}'
            for family, (m, n) in DIMS.items():
                ys = data[f'{seed}_{family}']
                if ys.shape != (120, m) or not np.isfinite(ys).all() or (np.diff(ys) < 0).any():
                    raise ValueError((seed, family))
                for epoch in epochs:
                    yield dict(case=f'mnist_s{seed}_E{epoch}_{family}', dataset=dataset,
                               model='MNIST-784-256-256-10', family=family, block=family[-1],
                               m=m, n=n, seed=seed, optimizer='adamw', epoch=epoch, step=215*epoch,
                               batch=256, source=source, source_sha256=sha,
                               checkpoint_sha256=str(hashes[epoch-1])), ys[epoch-1].copy()


def build(folder, out):
    arrays = {}
    for seed, (artifact, sha) in SOURCES.items():
        path = folder / f'ss_mnist_{artifact}.zip'
        if _sha(path) != sha:
            raise ValueError(f'Wrong MNIST artifact: {path}')
        with zipfile.ZipFile(path) as z:
            packed = z.read(f'MNIST_AdamW_Augmented120_Seed_{seed}.zip')
        with zipfile.ZipFile(io.BytesIO(packed)) as inner:
            prefix = f'runs/augmented/seed_{seed}/'
            meta = json.loads(inner.read(prefix + 'done.json'))
            if (meta['spec']['seed'] != seed or not meta['verification']['passed']
                    or meta['endpoint_epoch'] != 120 or meta['spec']['arm'] != 'adamw'
                    or not meta['spec']['augmentation']):
                raise ValueError(f'Invalid training metadata: {seed}')
            arrays[f'{seed}_hashes'] = [meta['checkpoint_hashes'][f'epoch_{e:04d}.pt']
                                        for e in range(1, 121)]
            rows = {key: [] for key in DIMS}
            for e in range(1, 121):
                raw = inner.read(prefix + f'spectra/epoch_{e:03d}.npz')
                with np.load(io.BytesIO(raw), allow_pickle=False) as spec:
                    for key in rows:
                        rows[key].append(np.sort(spec[key]))
            for key, values in rows.items():
                arrays[f'{seed}_{key}'] = np.stack(values)
        del packed
    np.savez_compressed(out, **arrays)
    print(_sha(out), out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    build(**vars(parser.parse_args()))
