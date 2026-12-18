"""Select before examining test partners. Choices pool up to fifteen dependent candidates."""
from pathlib import Path
import gzip,csv,sys,statistics,collections,math
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('dyadic/optimizers/pilot')
records=collections.defaultdict(list)
for solver in ['trf','dogbox','lbfgsb']:
    for path in sorted(folder.glob(solver+'-*.csv.gz')):
        with gzip.open(path,'rt') as f:
            for row in csv.DictReader(f):
                if row['true_alpha']:records[row['label']].append(row)
assert records and all(len(v)==15 for v in records.values())
scored=collections.defaultdict(list)
for label,items in records.items():
    for metric in ['cost','KS','tail_KS','AD','joint6','joint4']:
        q=[r for r in items if r['status']=='ok' and math.isfinite(float(r[metric]))]
        win=min(q,key=lambda r:(float(r[metric]),float(r['cost']),r['method'],r['solver'])) if q else {}
        scored[(items[0]['cohort'],items[0]['stratum'],metric)].append(win)
out=[]
for (suite,kind,metric),items in sorted(scored.items()):
    ok=[r for r in items if r]
    result=dict(suite=suite,kind=kind,score=metric,attempts=len(items),returned=len(ok))
    for solver in ['trf','dogbox','lbfgsb']:
        result[solver]=sum(r['solver']==solver for r in ok)
    for score in ['onset_err','alpha_err','rank_err','test_KS','test_AD']:
        result[score]=statistics.mean(float(r[score]) for r in ok) if ok else None
    for hit in ['hit','joint_hit']:
        result[hit]=sum(r[hit]=='True' for r in ok)
    out.append(result)
with (folder/'selection.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
