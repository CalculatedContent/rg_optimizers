"""Freeze the publisher's current final base releases, prior to any measurement.
No model code is downloaded or run here. Exact Git and LFS identities are saved."""
import csv
import json
import re
from pathlib import Path
from huggingface_hub import HfApi

MODELS = [('17m',17,7,256),('32m',32,10,384),('68m',68,19,512),
          ('150m',150,22,768),('400m',400,28,1024),('1b',1000,28,1792)]
api=HfApi()
rows=[]
for suffix,size,depth,width in MODELS:
    repo='jhu-clsp/ettin-decoder-'+suffix
    info=api.model_info(repo,revision='main',files_metadata=True,token=False)
    sha=info.sha
    assert re.fullmatch(r'[a-f0-9]{40}',sha), (repo,sha)
    files={f.rfilename:f for f in info.siblings}
    assert {'config.json','tokenizer.json'} <= files.keys(),repo
    weights=sorted(n for n in files if n.startswith('model') and '/' not in n and n.endswith('.safetensors'))
    if not weights:
        weights=['pytorch_model.bin']
    hashes=[files[n].lfs.sha256 for n in weights]
    assert all(re.fullmatch(r'[a-f0-9]{64}',h) for h in hashes)
    rows.append(dict(family='Ettin', model='ettin-decoder-'+suffix, nominal_M=size,
        group='final-base',repo=repo,main=sha,sha=sha,step=0,tag='publisher-final-main',
        unit='endpoint',available=1,subdir='',raw='',revision=sha,token_repo='',token_sha='',
        token_dir='',bos='',bosspec='',context=256,expected_lfs=','.join(hashes),
        expected_depth=depth,expected_width=width))
    print('PIN',repo,sha,','.join(hashes),flush=True)
with Path('ettin_endpoints.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
