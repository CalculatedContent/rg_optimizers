import csv, json,re,sys
from pathlib import Path
src=Path("survey")
prev=list(csv.DictReader(open('archive/legacy/original_selection.csv')))
seen={r['revision'] for r in prev}
models={'ettin-decoder-17m':184,'ettin-decoder-32m':16,'ettin-decoder-68m':8,'Gemstone-256x23':16,'Gemstone-256x27':8,'Gemstone-384x13':8,'Gemstone-512x12':8,'Gemstone-256x23_lr_ablation':8}
def choose(k,n):return [int((i+.5)*k/n) for i in range(n)]
def build():
 for model,n in models.items():
    q=json.load(open(src/(model+'.json')))
    a=sorted((int(re.search('[0-9]+',tag).group()),tag,v) for tag,v in q['refs'].items() if re.fullmatch(r'step_?\d+',tag))
    y=[r for r in a if r[-1] not in seen]
    assert len(y)>=n
    for idx in choose(len(y),n):
        step,tag,v=y[idx]
        yield dict(model=model,repo=q['repo'],main=q['main'],revision=v,step=step,tag=tag,available=len(a),family='Ettin' if model.startswith('ettin') else 'Gemstones',axis='step')
a=list(build())
with open('dense.csv','w') as f:
 w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
print(len(a))
