"""Read one pinned Qwen checkpoint and reconstruct the independently edited MIT variants.

Implements the BF16 reconstruction described by RikiyaT/lm_understand-logs,
exp8_math/code/apply_edit.py and st_numpy.py. No third-party model code is run.
"""
import hashlib
import json
import os
import shutil
import struct
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import numpy as np

MIT_REV = '4d09ba6d6a7e891dd8063974dfe81b3d78e3494f'
BASE_REV = '2fc06364715b967f1860aea9cf38778875588b17'
BASE_REPO = 'Qwen/Qwen3.5-0.8B'
BASE_FILE = 'model.safetensors-00001-of-00001.safetensors'
BASE_SHA = '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
RUNS = {'p10c': (30, 72986982), 'p25c': (1, 262144), 'p50c': (2, 130188)}
EDITS = {
    'p10c': '363d37753f76ac214c614748ad4a119b9394cf30801ad54af1e4bc27eefe468f',
    'p25c': '66e4a61c6fcfc52f86b3e99f872635a6866bd262395f218e45f47fe4ab4246b0',
    'p50c': 'e92a92aafd1f1068b4fd94aa0fbe081ba3ddea2047ee7bcac7161d861be299e7',
}


def _download(path, url, sha=None, local=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            if not path.exists():
                tmp = path.with_suffix(f'.{os.getpid()}.part')
                if local:
                    shutil.copyfile(local, tmp)
                elif path.name == BASE_FILE and attempt < 2:
                    from huggingface_hub import hf_hub_download
                    cached = hf_hub_download(BASE_REPO, BASE_FILE, revision=BASE_REV)
                    shutil.copyfile(cached, tmp)
                else:
                    with urllib.request.urlopen(url, timeout=120) as response, tmp.open('wb') as out:
                        shutil.copyfileobj(response, out, length=2**20)
                tmp.replace(path)
            if sha:
                with path.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
                        raise ValueError(f'{path} SHA256 mismatch')
            return
        except Exception as exc:
            if attempt == 3 or path.exists():
                raise
            print(f'Retrying {path.name} after {type(exc).__name__}', flush=True)
            time.sleep(2**attempt)


def prepare_qwen(directory='qwen_data'):
    """Stage the complete checkpoint plus six small MIT files for reuse by shards."""
    root = Path(directory)
    _download(root / BASE_FILE, f'https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{BASE_FILE}',
              BASE_SHA, os.getenv('QWEN_PATH'))
    mit = os.getenv('MIT_ROOT')
    for run in RUNS:
        for fname in ('manifest.json', 'edit.npz'):
            rel = f'exp8_math/runs/{run}/edit/{fname}'
            _download(root / run / fname,
                      f'https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/{MIT_REV}/{rel}',
                      EDITS[run] if fname == 'edit.npz' else None, Path(mit) / rel if mit else None)
    return root


def _f32(bits):
    values = bits.astype('<u4')
    values <<= 16
    return values.view('<f4')


def _edited(bits, t, z, i):
    name = t['name']
    if (bits.dtype != np.dtype('<u2') or list(bits.shape) != t['shape']
            or hashlib.sha256(bits).hexdigest() != t['base_sha256']):
        raise ValueError(f'Base tensor mismatch for {name}')
    if t['form'] == 'lowrank':
        a, b = z[f't{i}_a'], z[f't{i}_b']
        w = _f32(bits).astype(np.float64)
        for k in range(a.shape[1]):
            w += np.outer(a[:, k], b[k])
        # Round float32 to the nearest even BF16, then apply the published bit fixups.
        u = w.astype('<f4').view('<u4').astype(np.uint64)
        edited = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype('<u2')
    elif t['form'] == 'sparse':
        edited = bits.copy()
    else:
        raise ValueError(t['form'])
    edited.reshape(-1)[z[f't{i}_idx']] = z[f't{i}_val']
    if (hashlib.sha256(edited).hexdigest() != t['edited_sha256']
            or np.count_nonzero(edited != bits) != t['changed_entries']):
        raise ValueError(f'Edited tensor mismatch for {name}')
    return _f32(edited)


def iter_qwen(shard=0, shards=1, directory='qwen_data'):
    """Yield (name, base_float32, changed_float32_by_run) for every assigned tensor.

    No dimensionality or name filter. An absent run key means exact inheritance.
    """
    if not 0 <= shard < shards:
        raise ValueError((shard, shards))
    root = prepare_qwen(directory)
    with ExitStack() as stack:
        f = stack.enter_context((root / BASE_FILE).open('rb'))
        size, = struct.unpack('<Q', f.read(8))
        header = json.loads(f.read(size))
        header.pop('__metadata__', None)
        changes = {}
        for run, expected in RUNS.items():
            ts = json.loads((root / run / 'manifest.json').read_text())['tensors']
            if (len({t['name'] for t in ts}), sum(t['changed_entries'] for t in ts)) != expected:
                raise ValueError(f'Incomplete manifest {run}')
            archive = stack.enter_context(np.load(root / run / 'edit.npz', allow_pickle=False))
            for i, t in enumerate(ts):
                if t['name'] not in header:
                    raise KeyError(t['name'])
                changes.setdefault(t['name'], {})[run] = (t, archive, i)
        for name in sorted(header)[shard::shards]:
            meta = header[name]
            start, end = meta['data_offsets']
            f.seek(8 + size + start)
            dtype = {'F32': '<f4', 'BF16': '<u2', 'F16': '<f2'}[meta['dtype']]
            bits = np.frombuffer(f.read(end - start), dtype=dtype).reshape(meta['shape'])
            edits = {r: _edited(bits, *args) for r, args in changes.get(name, {}).items()}
            base = _f32(bits) if meta['dtype'] == 'BF16' else bits.astype(np.float32)
            yield name, base, edits
            del bits, base, edits


if __name__ == '__main__':
    print('Staged Qwen data:', prepare_qwen())
