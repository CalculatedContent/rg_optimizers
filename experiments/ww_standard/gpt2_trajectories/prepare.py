"""Recover the pinned endpoints and inventory public checkpoint histories without loading weights."""
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
DATA = 'charlesmartin14/weightwatcher-pretraining-ladders'
PREFIX = 'ww_standard/gpt2_trajectories'
MANIFEST = '736d3334849dd166825d6e70724aedeb76001683902a19b250b5d10839f22159'
api = HfApi(token=False)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    p.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def table(p, columns, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, columns, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def seal(folder):
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p != folder/'SHA256SUMS')
    (folder/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(folder)}\n' for p in files))


def endpoints(src):
    assert sha(src/'SHA256SUMS') == MANIFEST
    for line in (src/'SHA256SUMS').read_text().splitlines():
        h, fn = line.split('  ', 1)
        assert sha(src/fn) == h
    inputs = json.loads((src/'inputs.json').read_text())
    windows = json.loads((src/'windows.json').read_text())
    base = OUT/'protocol'
    base.mkdir(exist_ok=True, parents=True)
    for name in ['inputs.json', 'windows.json', 'windows.npy', 'SHA256SUMS']:
        shutil.copyfile(src/name, base/('endpoint-manifest.txt' if name=='SHA256SUMS' else name))
    summary = list(csv.DictReader((src/'summary.csv').open()))
    index = []
    for pin in inputs['models']:
        key = pin['model']
        record = json.loads((src/key/'record.json').read_text())
        assert record['verified_weight_sha256'] == pin['lfs'] and record['sha']==pin['sha']
        for score in (record['test'], record['common']):
            assert all(score[k] == windows[k] for k in windows)
            assert len(score['nll']) == 64 and score['targets'] == 16384
            loss = math.fsum(score['nll']) / 16384
            assert math.isclose(loss,score['loss']) and math.isclose(math.exp(loss),score['ppl'])
        matrices = list(csv.DictReader((src/key/'matrices.csv').open()))
        assert len(matrices)==len({(a['ww_role'],a['ww_block'],a['ww_estimator']) for a in matrices})==172
        assert {a['run_sha'] for a in matrices} == {pin['sha']}
        folder = OUT / pin['repo'] / 'final'
        folder.mkdir(exist_ok=True,parents=True)
        for name in ['score.json','record.json','matrices.csv','metrics.parquet']:
            shutil.copyfile(src/key/name,folder/name)
        means = [row for row in summary if row['model']==key]
        assert len(means)==10
        table(folder/'summary.csv', list(means[0]), means)
        seal(folder)
        index.append(dict(repo=pin['repo'], checkpoint='final', revision=pin['sha'],
                          weight_sha256=pin['lfs'], source_run='52057787834-1',
                          loss=record['test']['loss'], ppl=record['test']['ppl'],
                          mle_fits=sum(a['status']=='success' and a['ww_estimator']=='MLE' for a in matrices),
                          slope_mp_fits=sum(a['status']=='success' and a['ww_estimator']=='Slope-MP' for a in matrices),
                          matrices=len(matrices)//2, path=folder.relative_to(OUT).as_posix()))
    assert len(index)==5
    table(OUT/'checkpoints.csv',list(index[0]),index)
    return inputs['models']


def scan(pin):
    repo = pin['repo']
    refs = api.list_repo_refs(repo)
    heads = {r.name:r.target_commit for r in [*refs.branches,*refs.tags]}
    revisions = {}
    errors=[]
    for rev in sorted(set(heads.values())|{pin['sha']}):
        try:
            for c in api.list_repo_commits(repo,revision=rev):
                revisions[c.commit_id] = dict(title=c.title,date=c.created_at.isoformat())
        except Exception as e:
            errors.append([rev,str(e)[:240]])
    models = [m.id for m in api.list_models(author=pin['model']) if re.search('gpt|fineweb|checkpoint|step[-_]?[0-9]',m.id,re.I)]
    unique = set()
    for rev,info in revisions.items():
        try:
            m = api.model_info(repo,revision=rev,files_metadata=True)
            assert m.sha == rev
            weights=[]
            for f in m.siblings:
                name=f.rfilename
                if not (re.search(r'\.(safetensors|pt|bin|pth|ckpt|gguf|onnx|npz|msgpack|h5|pkl|tar|zip)$',name,re.I)
                        or (f.size or 0)>50000000):
                    continue
                h=f.lfs.sha256 if f.lfs else None
                weights.append(dict(path=name,sha256=h,bytes=f.size,blob=f.blob_id,
                                    same_as_final=(h==pin['lfs'])))
                if h and h!=pin['lfs'] and name.endswith('.safetensors'):
                    unique.add(h)
            info['files']=weights
        except Exception as e:
            errors.append([rev,str(e)[:240]])
    return dict(repo=repo,refs=heads,revisions=revisions,related=models,
                other_safetensors=sorted(unique),errors=errors)


def prepare(src):
    pins=endpoints(src)
    overview=[]
    for pin in pins:
        try:
            r=scan(pin)
        except Exception as e:
            r=dict(repo=pin['repo'],errors=[str(e)[:240]],refs={},revisions={},other_safetensors=[])
        dump(OUT/pin['repo']/'history.json',r)
        row=dict(repo=r['repo'],refs=len(r['refs']),revisions=len(r['revisions']),
                 other_safetensors=len(r['other_safetensors']),errors=len(r['errors']))
        overview.append(row)
        print('DISCOVERY',row,flush=True)
    table(OUT/'inventory.csv',list(overview[0]),overview)
    shutil.copyfile(ROOT/'README.md', OUT/'README.md')
    seal(OUT)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
