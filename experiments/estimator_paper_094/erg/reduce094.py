"""Reduce fresh one-layer predictions. Keep unmatched attempts and denominators."""
import sys, json, statistics, collections, pathlib, csv
from pathlib import Path

paths = sorted(Path(sys.argv[1]).glob('*/diagnostics/interventions.jsonl'))
out = Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
seen = set()
groups = collections.defaultdict(dict)
allrows=[]
def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
for p in paths:
    for r in read(p):
        key=(r['cohort'],r['checkpoint'],r['layer'])
        group=('setol_holdout' if r['seed']>=2 else 'setol_development') if key[0].startswith('setol') else ('muon' if 'muon' in key[0] else key[0])
        assert r['method'] not in groups[group].setdefault(key,{})
        groups[group][key][r['method']] = r
        allrows.append({k:r[k] for k in ('cohort','checkpoint','checkpoint_sha256','seed','layer','method','rank','validation_pass','test_nll_delta','test_accuracy_delta','retained_energy')} | {'group':group,'validation_agreement':r['validation']['agreement'],'validation_nll':r['validation']['nll']})
assert allrows
with (out/'interventions.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(allrows[0]))
    writer.writeheader()
    writer.writerows(allrows)
summary=[]
for group,rows in sorted(groups.items()):
    for name in ['Slope_MP','MLE_KS10','WW_original']:
        keys=[name+'_start',name+'_geometric','arithmetic']
        paired=[r for r in rows.values() if all(k in r for k in keys)]
        if not paired: continue
        vals=[(r[keys[0]]['validation_pass'],r[keys[1]]['validation_pass']) for r in paired]
        d=dict(group=group, method=name, all_layers=len(rows), paired=len(paired),
            start_pass=sum(a for a,b in vals),geometric_pass=sum(b for a,b in vals),
            gain=sum(not a and b for a,b in vals),loss=sum(a and not b for a,b in vals),
            arithmetic_pass=sum(r['arithmetic']['validation_pass'] for r in paired),
            start_med=statistics.median(r[keys[0]]['rank'] for r in paired),
            geometric_med=statistics.median(r[keys[1]]['rank'] for r in paired),
            arithmetic_med=statistics.median(r['arithmetic']['rank'] for r in paired))
        print('PAIR',json.dumps(d))
        summary.append(d)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
# Compact records also permit an independent check via the workflow logs.
for r in allrows:
    print('ROW',json.dumps([r[k] for k in ('group','checkpoint_sha256','layer','method','rank','validation_pass','test_nll_delta')]))
print('complete artifacts',len(paths),'of 31 expected')
assert len(paths)==31
