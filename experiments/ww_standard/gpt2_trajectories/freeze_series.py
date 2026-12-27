"""Inspect exact pretraining paths on public Hub repositories. No external code."""
import json
import re
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=False)
sub = 'submarat/gpt2-small-fineweb-edu-10b-checkpoints'
seed = 'psychometrics-ai/seedling-124m-gpt2'
other = ['timaeus/gpt-2-small-log-spacing', 'mission-impossible-lms/no-shuffle-gpt2',
         'rahuliyer/gpt2-small-fineweb-edu']
out = Path('public-index')
out.mkdir(exist_ok=True)


def inspect(repo, ref='main'):
    info = api.model_info(repo,revision=ref,files_metadata=True)
    assert not info.private and not info.gated
    weights = [dict(path=f.rfilename,sha256=f.lfs.sha256 if f.lfs else None,size=f.size)
        for f in info.siblings if f.rfilename.endswith(('.pt','.bin','.safetensors')) and f.size>100000000]
    return dict(revision=info.sha,files=[f.rfilename for f in info.siblings
                if f.rfilename in ('tokenizer.json','config.json','vocab.json','merges.txt')],
                weights=weights)


for repo in [sub,seed]+other:
    rows={}
    try:
        refs=api.list_repo_refs(repo)
        rows['refs']={r.name:r.target_commit for r in [*refs.branches,*refs.tags]}
        rows['main']=inspect(repo)
        if repo==seed:
            for tag in '0 10M 30M 100M 300M 1B 3B 7B 10B 15B 20B'.split():
                rows[tag]=inspect(repo,tag)
    except Exception as e:
        rows['error']=str(e)[:300]
    print(repo,len(rows.get('refs',{})),len(rows.get('main',{}).get('weights',[])),rows.get('error','ok'))
    (out/(repo.split('/')[0]+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
