"""Convert the saved public-index artifact into the frozen two-run plan."""
from pathlib import Path
import re, json
import csv
import sys

folder=Path(sys.argv[1])
sub=json.loads((folder/'submarat.json').read_text())['main']
seed=json.loads((folder/'psychometrics-ai.json').read_text())
rows=[]

def entry(model,repo,main,rev,step,unit,tag,weight):
    assert re.fullmatch('[0-9a-f]{40}',rev)
    assert re.fullmatch('[0-9a-f]{64}',weight['sha256'])
    rows.append(dict(model=model,repo=repo,main=main,sha=rev,step=step,unit=unit,tag=tag,
                     filename=weight['path'],expected_lfs=weight['sha256'],size=weight['size']))

for w in sorted(sub['weights'],key=lambda a:a['path']):
    n=w['path']
    step=19073 if n=='ckpt_final.pt' else int(re.fullmatch(r'ckpt_(\d+).pt',n)[1])
    entry('submarat','submarat/gpt2-small-fineweb-edu-10b-checkpoints',
          sub['revision'],sub['revision'],step,'step',str(step),w)
assert [r['step'] for r in rows]==list(range(2000,18001,2000))+[19073]
for tag in '0 10M 30M 100M 300M 1B 3B 7B 10B 15B 20B'.split():
    info=seed[tag]
    w,=info['weights']
    assert w['path']=='model.safetensors' and 'config.json' in info['files']
    assert info['revision']==seed['refs'][tag]
    approx=0 if tag=='0' else int(tag[:-1])*{'M':10**6,'B':10**9}[tag[-1]]
    entry('seedling','psychometrics-ai/seedling-124m-gpt2',seed['main']['revision'],
          info['revision'],approx,'approx_tokens',tag,w)
assert seed['20B']['weights']==seed['main']['weights']
assert len(set(r['expected_lfs'] for r in rows))==len(rows)==21
with (Path(__file__).parent/'series'/'plan.csv').open('w') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
