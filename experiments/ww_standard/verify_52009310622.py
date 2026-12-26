"""Read-only check of Ettin input and destination hashes. No model weights loaded."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tokenizers import Tokenizer

root = Path('out')
digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
api = HfApi()
repo = 'charlesmartin14/weightwatcher-pretraining-ladders'
prefix = 'ww_standard/ettin_endpoints/52009310622-1/'
revision = api.dataset_info(repo).sha
print('HF revision', revision, flush=True)
names = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
assert len(names) == 25
checks = {}
for name in sorted(names):
    paths = ['collection/' + name]
    if name[0].isdigit():
        paths.append('shards/' + name[0] + '/' + name)
    elif name.startswith('environment-'):
        paths.append('shards/' + name[-5] + '/' + name)
    for path in paths:
        file = hf_hub_download(repo_id=repo, repo_type='dataset', filename=prefix + path,
                               revision=revision)
        checks[path] = digest(file)
        assert checks[path] == digest(root / name), path
print('HF archive matched', len(checks), flush=True)
spec = json.loads((root/'ettin_endpoints.json').read_text())['splits']['test']
file = hf_hub_download(repo_id=spec['dataset'], repo_type='dataset', revision=spec['revision'],
                       filename=spec['file'], token=False)
text = '\n\n'.join(pq.read_table(file, columns=['text'])['text'].to_pylist())
pins = list(csv.DictReader((root/'ettin_endpoints.csv').open()))
assert len(pins) == 6
hashids = lambda x: hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()
for i, pin in enumerate(pins):
    record = json.loads((root/str(i)/'record.json').read_text())
    cp = record['checkpoint']
    s = record['scores']['test']
    info = api.model_info(pin['repo'], revision=pin['sha'], files_metadata=True, token=False)
    weights = sorted((f.rfilename, f.lfs.sha256) for f in info.siblings
                     if f.rfilename.startswith('model') and '/' not in f.rfilename and f.rfilename.endswith('.safetensors'))
    if not weights:
        weights = [(f.rfilename, f.lfs.sha256) for f in info.siblings if f.rfilename=='pytorch_model.bin']
    assert info.sha == cp['sha'] == pin['main'] == pin['sha']
    assert weights and ','.join(h for _,h in weights) == pin['expected_lfs'] == cp['weights_sha256']
    files = {}
    for name in ['tokenizer', 'config']:
        files[name] = hf_hub_download(repo_id=pin['repo'], revision=info.sha, filename=name+'.json', token=False)
        assert digest(files[name]) == cp[name+'_sha256']
    tok = Tokenizer.from_file(files['tokenizer'])
    tok.no_truncation()
    tok.no_padding()
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype='<i8')
    starts = np.linspace(0, len(ids)-257, 64, dtype=int)
    windows = np.stack([ids[j:j+257] for j in starts])
    assert not pin['bos'] and s['window_starts']==starts.tolist()
    assert hashids(windows)==s['target_sha'] and hashids(windows[:,1:])==s['labels_sha']
    print(pin['model'], 'LFS, config, tokenizer, targets OK', s['target_sha'], s['labels_sha'], flush=True)
Path('audit.json').write_text(json.dumps(dict(repo=repo, revision=revision, prefix=prefix,
    files=checks, model_pins=pins, target_sha=s['target_sha'], labels_sha=s['labels_sha']), indent=2)+'\n')
