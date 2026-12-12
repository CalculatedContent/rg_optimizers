"""Fetch the archived batches in input/artifacts.json using GitHub CLI.
Use only with the frozen manifest. The byte-level digests are checked in export_archives.
"""
import json,subprocess,sys
from pathlib import Path
from export_archives import run
arm=sys.argv[1]
assert arm in ('adamw','long')
out=Path('raw')
out.mkdir(exist_ok=True)
n=0
for entry in json.loads(Path('input/artifacts.json').read_text()):
    if (arm=='adamw') != (entry['run']==45393623223):continue
    num=int(entry['artifact'])
    with (out/f'{num}.zip').open('wb') as fp:
        subprocess.run(['gh','api',f'repos/CalculatedContent/rg_optimizers/actions/artifacts/{num}/zip'],stdout=fp,check=True)
    run(entry,out)
    n+=1
assert n==5
