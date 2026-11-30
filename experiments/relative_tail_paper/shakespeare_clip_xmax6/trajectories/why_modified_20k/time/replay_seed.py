"""Reconstruct the original modified-AdamW saved weights and the next 1,000 steps, one seed at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from zipfile import ZipFile
import pandas as pd

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retrieve(dest,entry,local=None):
    if dest.exists() and sha(dest)==entry['sha256']:return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:temp=Path(f.name)
    try:
        if local:shutil.copyfile(local,temp)
        else:
            with urllib.request.urlopen(entry['url'],timeout=180) as request,temp.open('wb') as f:
                shutil.copyfileobj(request,f)
        if sha(temp)!=entry['sha256']:raise ValueError(f'Incorrect SHA-256 for {dest.name}')
        temp.replace(dest)
    finally:temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=range(1340,1345))
    p.add_argument('--work',type=Path,default=Path('replay'))
    p.add_argument('--checkpoint',type=Path,help='Original seed-specific checkpoints.zip for offline use')
    p.add_argument('--study-inputs',type=Path,help='Original experiment_inputs.zip for offline use')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();work=a.work.resolve()/f'seed_{a.seed}';work.mkdir(exist_ok=True,parents=True)
    sources=json.loads((HERE/'sources.json').read_text());code=HERE/'frozen_training_code.zip'
    assert sha(code)==sources['frozen_training_code_sha256'] and sha(HERE/'continue_adam.py')==sources['continuation_sha256']
    src=work/'source'
    with ZipFile(code) as z:
        for member in z.namelist():
            dest=(src/member).resolve()
            if not dest.is_relative_to(src.resolve()):raise ValueError(member)
            dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(member))
    parent=work/'checkpoints.zip';retrieve(parent,sources['parents'][str(a.seed)],a.checkpoint)
    entry=sources['original_study_inputs'];inputs=work/'experiment_inputs.zip';retrieve(inputs,entry,a.study_inputs)
    with ZipFile(inputs) as z:corpus=z.read(entry['corpus_member'])
    assert hashlib.sha256(corpus).hexdigest()==entry['corpus_sha256']
    corpus_path=src/'2026-11-24_five_seeds'/entry['corpus_member']
    corpus_path.parent.mkdir(exist_ok=True,parents=True);corpus_path.write_bytes(corpus)
    fits=pd.read_csv(HERE/'nearby_layer_fits.csv.gz')
    refs=fits[(fits['mode']=='off')&(fits.seed==a.seed)][['arm','seed','step','layer','archived_alpha','archived_D','archived_k','archived_N']].rename(columns=lambda s:s.replace('archived_',''))
    refs.to_csv(work/'references.csv',index=False,float_format='%.12g')
    if a.prepare_only:return
    results=work/'recovered'
    subprocess.run([sys.executable,str(HERE/'nearby.py'),'--seed',str(a.seed),'--checkpoint',str(parent),'--source',str(src),
         '--continuation',str(HERE),'--manifest',str(HERE/'parent_sources.json'),'--adapter',str(HERE),
         '--reference',str(work/'references.csv'),'--out',str(results)],check=True)
    result=pd.read_csv(results/'fits.csv');raw=result[result['mode']=='off']
    assert len(raw)==len(refs) and (raw.k_retained==raw.archived_k).all() and (raw.N==raw.archived_N).all()
    assert raw.delta_untrimmed_alpha.abs().max()<1e-3 and raw.delta_untrimmed_D.abs().max()<1e-4
    out=pd.read_csv(results/'evaluations.csv').set_index('step')
    original=pd.read_csv(HERE/'nearby_evaluations.csv').query('seed==@a.seed').set_index('step')
    assert original.index.sort_values().equals(out.index.sort_values())
    for m in ['test_loss','validation_loss']:
        assert (out[m]-original['archived_'+m]).abs().max()<2e-6
    print(f'{a.seed}: verified every archived layer support and held-out loss')


if __name__=='__main__':main()
