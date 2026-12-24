"""Stable provenance index from the sampled public Hub metadata, plus release counts."""
import csv,json,sys
from pathlib import Path
from collections import Counter
from show import L
from itertools import groupby
plans=sys.argv[1:]
rows=list(r for plan in plans for r in csv.DictReader(open(plan+'.csv'))
          if not(plan=='medium' and 'more' in plans and r['model'].startswith('convergent-')))
with open('plan.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert all(int(v)>=5 for v in Counter(r['model'] for r in rows).values())
assert len(set((r['repo'],r['revision']) for r in rows))==len(rows)
by_model=[]
for name,grp in groupby(rows,key=lambda r:r['model']):
    v=list(grp);row=v[0]
    out={q:row[q] for q in ['family','model','group','nominal_M','available','context','unit']}
    out.update(selected=len(v),first=v[0]['step'],last=v[-1]['step'],hf='https://huggingface.co/'+row['repo'])
    by_model.append(out)
with open('series.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(by_model[0]));w.writeheader();w.writerows(by_model)
print(len(rows),'planned releases from',len(by_model),'runs in',len({q['family'] for q in rows}),'study labels')
