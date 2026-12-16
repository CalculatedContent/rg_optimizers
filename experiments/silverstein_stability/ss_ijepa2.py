"""Meta I-JEPA ViT-H/14 ImageNet-22K. Offline reader and one-time extractor.

Run 'python ss_ijepa2.py OUTDIR' with NumPy, safetensors and curl.
Only the fixed 193 spectra are saved. No checkpoint is kept.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

MODEL = 'facebook/ijepa_vith14_22k'
REV = 'ba3c4513ca2b0f0c010f80ae2265b3dbe1083039'
MODEL_SHA = 'a4f270231ec442c39788b175a982d7fae0b0ede990271604ec0e8ef6989ff478'
URL = f'https://huggingface.co/{MODEL}/resolve/{REV}/model.safetensors'
ARCHIVE = 'ss_ijepa2.npz'
FAMILIES = {'attention.attention.key': 'K', 'attention.attention.query': 'Q',
            'attention.attention.value': 'V', 'attention.output.dense': 'O',
            'intermediate.dense': 'mlp_up', 'output.dense': 'mlp_down'}


def _sha(path):
    with open(path, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def _manifest():
    yield -1, 'patch', 'embeddings.patch_embeddings.projection.weight', 588, 1280
    for i in range(32):
        for name, family in FAMILIES.items():
            n = 5120 if family.startswith('mlp_') else 1280
            yield i, family, f'encoder.layer.{i}.{name}.weight', 1280, n


def _extract(path, out):
    from safetensors import safe_open
    if _sha(path) != MODEL_SHA:
        raise ValueError("Unexpected I-JEPA 22k checkpoint SHA256")
    arrays = {}
    with safe_open(str(path), framework='numpy') as model:
        for block, family, key, m, n in _manifest():
            weight = model.get_tensor(key)
            w = weight.astype(np.float64).reshape(len(weight), -1)
            if len(w) > w.shape[1]:
                w = w.T
            if w.shape != (m, n):
                raise ValueError((key, w.shape, m, n))
            arrays[key] = np.linalg.eigvalsh(w @ w.T)
            if family == 'mlp_down':
                print(f'Extracted through block {block}', flush=True)
    np.savez_compressed(out, model_sha256=MODEL_SHA, **arrays)


def iter_cases(dataset, cache):
    """Read derived spectra from CACHE or a frozen copy beside this module."""
    if dataset != 'ijepa2':
        raise ValueError(dataset)
    path = Path(cache) / ARCHIVE
    if not path.is_file():
        path = Path(__file__).with_name(ARCHIVE)
    with np.load(path, allow_pickle=False) as data:
        if data['model_sha256'].item() != MODEL_SHA or len(data.files) != 194:
            raise ValueError('Invalid I-JEPA 22k manifest')
        for block, family, key, m, n in _manifest():
            y = data[key]
            if y.shape != (m,) or not np.isfinite(y).all() or np.any(np.diff(y) < 0):
                raise ValueError(key)
            yield dict(case=f'ijepa2_L{block}_{family}', dataset=dataset, model=MODEL,
                       family=family, block=str(block), m=m, n=n, source=URL,
                       tensor=key, source_sha256=MODEL_SHA), y


def build(cache):
    cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / 'model.safetensors'
        subprocess.run(['curl', '--proto', '=https', '-fLsS', '--retry', '3',
                        '--retry-all-errors', '--connect-timeout', '30', '--max-time',
                        '900', '--output', str(path), URL], check=True)
        out = Path(tmp) / ARCHIVE
        _extract(path, out)
        eligible = sum(min(y) > 1e-12 * max(y) for _, y in iter_cases('ijepa2', tmp))
        out = out.replace(cache / ARCHIVE)
        print(json.dumps(dict(eligible=int(eligible), total=193, sha256=_sha(out))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    build(parser.parse_args().cache)
