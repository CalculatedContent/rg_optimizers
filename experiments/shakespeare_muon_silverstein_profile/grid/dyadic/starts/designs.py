"""Summarize each control geometry separately after compare.py."""
import csv,gzip,sys
from pathlib import Path
from collections import defaultdict
from statistics import mean
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('dyadic/starts/out')
groups=defaultdict(list)
with gzip.open(folder/'control_fits.csv.gz','rt') as f:
    for row in csv.DictReader(f):
        groups[(row['suite'],row['kind'],row['method'])].append(row)
summary=[]
for key,rows in sorted(groups.items()):
    ok=[x for x in rows if x['status']=='ok']
    r=dict(zip(['suite','kind','method'],key),N=len(rows),resolved=len(ok))
    for metric in ['onset_error','alpha_error','rank_error','test_KS','test_AD']:
        vals=[float(x[metric]) for x in ok if x[metric]]
        r[metric]=mean(vals) if vals else None
    for metric in ['hit','joint_hit']:
        r[metric]=sum(x[metric]=='True' for x in rows) if rows[0]['true_alpha'] else None
    summary.append(r)
with (folder/'designs.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
    w.writeheader();w.writerows(summary)
