"""Offline SETOL and VGG spectra. No model weights or labels are in the bundle.

For re-extraction, save the source artifacts as <artifact_id>.zip in DIR.
SETOL comes from run 48641196478, VGG from run 49234828214.
Use 'OPENBLAS_NUM_THREADS=1 python ss_extra.py DIR OUTPUT.npz'.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ARCHIVE = 'ss_extra.npz'
SHA256 = '5210c2ea2737addc0970a9b9ecaf26c2a6e914d86818f78e51a28604ca941adc'
RUNS = {'setol': 48641196478, 'vgg': 49234828214}
COUNTS = {'setol': 90, 'vgg': 8}
SOURCES = {
    'setol-LR-32': (16452838159, '38e7afd9234ab736dce78cf27577559e90ca5a4ff07ebaff43291d1b501c594b'),
    'setol-LR-8': (16453258137, 'c492b8363cb73ed09fbed98a9a6e51315d0f3f962292eb9b86f7083e34467f48'),
    'setol-LR-1': (16453828565, 'd0d6ec6a676509ee97bce1f8907f578728d305d42d5679a43f3f1d051e7ebb08'),
    'setol-LR-2': (16454061949, 'dcb6679e4f73075f3f512338ba13a902389c698ec419a473f368c24838015995'),
    'setol-LR-16': (16454066605, 'd1b9803cf62d6ffb2bd8ee7906b9efa46dd3b6bd7f441cba4f213f318ff5bc2d'),
    'setol-LR-4': (16454201748, 'aa6d7fb0a126559c3592ade9ff25f8bd38cbc3fa1bf0ca0c7514d81d64e86d4a'),
    'vgg11': (16726387367, 'dc2772559ed7141d5287af2f0ab7de3668b1a7f89d2ce614b2aa9900523daf04'),
    'vgg16': (16727185974, '979a787beffbfb2a766eda20809b4ea4276748f9d03c640f7c7208d78d2e1f6f'),
    'vgg19': (16727311610, 'a9374f5acaf90b2f25afcb70a2e067d62af0dcc7cea454fc08e055bc9a4ff540'),
    'vgg13': (16727320155, '8528e69d97c764f4ec32f05d40b4f8607109edb9aa82ea426ca38b99f04124db'),
}


def _sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def iter_cases(dataset, cache):
    if dataset not in COUNTS:
        raise ValueError(dataset)
    path = Path(cache) / ARCHIVE
    if not path.is_file():
        path = Path(__file__).with_name(ARCHIVE)
    if _sha(path) != SHA256:
        raise ValueError(f'Unexpected SETOL/VGG panel: {path}')
    with np.load(path, allow_pickle=False) as data:
        rows = [r for r in json.loads(data['manifest'].item()) if r['dataset'] == dataset]
        if len(rows) != COUNTS[dataset] or len({r['case'] for r in rows}) != len(rows):
            raise ValueError(f'Bad panel size: {dataset}')
        for row in rows:
            y = data[row['case']]
            if y.shape != (row['m'],) or not np.isfinite(y).all() or np.any(np.diff(y) < 0):
                raise ValueError(row['case'])
            yield row, y


def _setol(z, name):
    factor = int(name.rsplit('-', 1)[1])
    for seed in range(5):
        raw = z.read(f'LR_{factor}/seed_{seed}/final.npz')
        with np.load(io.BytesIO(raw), allow_pickle=False) as ckpt:
            if int(ckpt['seed']) != seed or not np.isclose(float(ckpt['lr']), .01 * factor):
                raise ValueError(name)
            for i in range(3):
                w = ckpt[f'{2*i}.weight'].astype(float)
                m, n = sorted(w.shape)
                family = f'fc{i+1}'
                yield dict(case=f'setol_lr{factor}_s{seed}_{family}', dataset='setol',
                           model='SETOL-MNIST-784-300-100-10', family=family, block=str(i+1),
                           m=m, n=n, optimizer='sgd', seed=seed, lr=float(ckpt['lr']),
                           epoch=int(ckpt['epoch']), multiplier=factor,
                           checkpoint_sha256=hashlib.sha256(raw).hexdigest()), np.linalg.svd(w, compute_uv=False)**2


def _vgg(z, name):
    meta = {r['layer']: r for r in map(json.loads, z.read('fits.jsonl').splitlines())}
    for i in (1, 2):
        r = meta[f'FC{i}']
        if r['cohort'] != name or r['checkpoint'] != 'IMAGENET1K_V1':
            raise ValueError(name)
        y = np.load(io.BytesIO(z.read(f'FC{i}_spectrum.npy')), allow_pickle=False)
        yield dict(case=f'{name}_fc{i}', dataset='vgg', model=name, family=f'fc{i}',
                   block=str(i), m=int(r['m']), n=int(r['n']), weights_url=r['source_url'],
                   checkpoint_sha256=r['checkpoint_sha256']), y


def build(folder, out):
    spectra, rows = {}, []
    for name, (artifact, sha) in sorted(SOURCES.items()):
        path = folder / f'{artifact}.zip'
        if _sha(path) != sha:
            raise ValueError(f'Invalid artifact digest: {path}')
        with zipfile.ZipFile(path) as z:
            extract = _setol if name.startswith('setol') else _vgg
            for row, y in extract(z, name):
                run = RUNS[row['dataset']]
                row['source'] = f'https://github.com/CalculatedContent/rg_optimizers/actions/runs/{run}/artifacts/{artifact}'
                row['source_sha256'] = sha
                rows.append(row)
                spectra[row['case']] = np.sort(y)
    np.savez_compressed(out, manifest=json.dumps(rows, sort_keys=True), **spectra)
    print(_sha(out), out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    build(**vars(parser.parse_args()))
