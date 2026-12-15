"""Only accept exact SETOL recoveries for missing peak states."""
import csv,hashlib,numpy as np
from pathlib import Path
rows=list(csv.DictReader(open('manifest.csv')))
a=dict(np.load('inputs/dense.npz'))
byid={r['id']:r for r in rows}
for f in sorted(Path('retries').glob('retry-*/selection.csv')):
 with np.load(f.with_name('spectra.npz')) as z:
  for d in csv.DictReader(open(f)):
   i=d['id']
   r=byid[i]
   if r['selection']!='fallback_final' or d['status']!='verified_replay':continue
   assert all(d[k]=='1' for k in ('initial_exact','history_exact','final_exact'))
   assert float(d['value'])==float(r['best_test_accuracy']) and int(d['step'])==int(float(r['best_test_epoch']))
   a[i]=z[i]
   r.update(value=d['value'],step=d['step'],selection=d['status'],sha256=hashlib.sha256(np.sort(a[i]).astype('<f8').tobytes()).hexdigest(),source=r['source']+' '+f.parent.name)
print('Remaining final-only matrices',sum(r['selection']=='fallback_final' for r in rows))
with open('manifest.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed('inputs/dense.npz',**a)
