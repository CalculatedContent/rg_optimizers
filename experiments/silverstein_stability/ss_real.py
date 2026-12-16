"""Full, unnormalized squared singular values of three trained model families.

The frozen bundle contains eigenvalues and provenance only. The benchmark
uses NumPy and no network. To independently re-extract these spectra, run
this module with the pinned I-JEPA safetensors, the root of rg_optimizers
at MLP_REV and the pinned WikiText spectra.npz, in that order. Regeneration
requires safetensors and PyTorch. Compare with a numerical tolerance for
roundoff in small eigenvalues across BLAS implementations.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

BUNDLE = Path(__file__).with_name('ss_real.npz')
SHA256 = '15bd502e6cdd353dd03a537905a86411f0c91c5e89c70ba3613571bff9429020'
SIZES = {'ijepa': 193, 'mlp': 18, 'wiki103': 43}
IJEPA = 'facebook/ijepa_vith14_1k'
IJEPA_REV = 'f157467ea509bc356ff9f61fd3c0d840eec5e04e'
IJEPA_SHA = 'ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8'
RG = 'https://github.com/CalculatedContent/rg_optimizers/blob/'
MLP_REV = '46f8c4e50380a1c87e7f23280d6e14ff70cacefd'
MLP_DIR = 'experiments/adamw_modified/2026-11-15_fashion_mnist_mlp_experiment02/recovery/inputs'
WIKI_REV = '828c3bb5c0c876b88aced93019ec807213276300'
WIKI_PATH = 'experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/results/step-00043452/spectra.npz'
WIKI_SHA = 'ff34bc9175c45af30f4800fcbea819cbcee78646dc56dec4cf42675af72e53c3'


def _sha(path):
    with open(path, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def iter_cases(dataset, cache=None):
    """Yield all recorded spectra, including rank and dimension failures."""
    if dataset not in SIZES:
        raise ValueError(dataset)
    if _sha(BUNDLE) != SHA256:
        raise ValueError(f"Invalid frozen spectrum digest: {BUNDLE}")
    with np.load(BUNDLE, allow_pickle=False) as data:
        rows = json.loads(data['manifest'].item())
        subset = [row for row in rows if row['dataset'] == dataset]
        if len(subset) != SIZES[dataset] or len({r['case'] for r in subset}) != len(subset):
            raise ValueError(f"Invalid {dataset} manifest")
        for row in subset:
            spectrum = data[row['case']]
            if (spectrum.shape != (row['m'],) or row['m'] > row['n']
                    or not np.all(np.isfinite(spectrum)) or np.any(np.diff(spectrum) < 0)):
                raise ValueError(row['case'])
            yield row, spectrum


def _gram(w):
    w = w.astype(np.float64).reshape(len(w), -1)
    if len(w) > w.shape[1]:
        w = w.T
    return np.linalg.eigvalsh(w @ w.T)


def _extract_ijepa(path, eig_dir=None):
    from safetensors import safe_open
    if _sha(path) != IJEPA_SHA:
        raise ValueError("Incorrect I-JEPA checkpoint")
    families = {'attention.attention.key': 'K', 'attention.attention.query': 'Q',
                'attention.attention.value': 'V', 'attention.output.dense': 'O',
                'intermediate.dense': 'mlp_up', 'output.dense': 'mlp_down'}
    tensors = [(-1, 'patch', 'embeddings.patch_embeddings.projection.weight')]
    tensors.extend((i, family, f'encoder.layer.{i}.{name}.weight')
                   for i in range(32) for name, family in families.items())
    with safe_open(str(path), framework='numpy') as model:
        for i, family, key in tensors:
            shape = model.get_slice(key).get_shape()
            m, n = sorted([shape[0], int(np.prod(shape[1:]))])
            x = (_gram(model.get_tensor(key)) if eig_dir is None
                 else np.load(eig_dir / (key + '.npy'), allow_pickle=False))
            yield dict(case=f'ijepa_L{i}_{family}', dataset='ijepa', model=IJEPA,
                       family=family, block=str(i), m=m, n=n, tensor=key,
                       source=f'https://huggingface.co/{IJEPA}/blob/{IJEPA_REV}/model.safetensors',
                       source_sha256=IJEPA_SHA), x


def _extract_mlp(repo):
    import torch
    for path in sorted((repo / MLP_DIR).glob('*/*/seed_31003/resume.pt')):
        data = torch.load(path, map_location='cpu', weights_only=True)
        cfg, epoch = data['config'], data['epoch']
        tag = path.parents[2].name.replace('.', 'p')
        arm = cfg['arm']
        for i in (1, 2, 3):
            key = f'fc{i}.weight'
            w = data['model'][key].numpy()
            m, n = sorted(w.shape)
            yield dict(case=f'fashion_{tag}_{arm}_E{epoch}_fc{i}', dataset='mlp',
                       model='FashionMNIST-784-256-256-10', family=f'fc{i}', block=str(i),
                       m=m, n=n, optimizer=arm, seed=cfg['seed'], epoch=epoch, tensor=key,
                       batch=cfg['batch_size'], multiplier=cfg['multiplier'],
                       source=f'{RG}{MLP_REV}/{path.relative_to(repo).as_posix()}',
                       source_sha256=_sha(path)), _gram(w)


def _extract_wiki(path):
    if _sha(path) != WIKI_SHA:
        raise ValueError("Incorrect WikiText-103 archive")
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            if key == 'EMBED':
                block, family, n = '-1', 'embed', 50304
            else:
                block, family = key[1:].split('_', 1)
                n = 1024 if family.startswith('MLP') else 384
                family = {'MLP_GATE': 'mlp_gate', 'MLP_IN': 'mlp_up',
                          'MLP_OUT': 'mlp_down'}.get(family, family)
            yield dict(case=f'wiki103_{key}', dataset='wiki103', model='Modern29M-FullAttnRes',
                       family=family, block=block, m=len(data[key]), n=n, tensor=key,
                       optimizer='adamw', seed=42, step=43452, source_sha256=WIKI_SHA,
                       source=f'{RG}{WIKI_REV}/{WIKI_PATH}'), data[key]


def build(model, repo, wiki, out, eig_dir=None):
    spectra, rows = {}, []
    for group in (_extract_ijepa(model, eig_dir), _extract_mlp(repo), _extract_wiki(wiki)):
        for row, x in group:
            rows.append(row)
            spectra[row['case']] = np.sort(np.asarray(x, dtype='<f8'))
    if len(spectra) != sum(SIZES.values()):
        raise ValueError('Missing or duplicate matrices')
    np.savez_compressed(out, manifest=json.dumps(rows, sort_keys=True), **spectra)
    print(_sha(out), out)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('repo', type=Path)
    parser.add_argument('wiki', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.model, args.repo, args.wiki, args.output)
