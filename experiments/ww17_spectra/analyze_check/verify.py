"""Summarize exact equality, coverage and the held-spectrum controls."""
import csv
from collections import Counter
from pathlib import Path
import statistics
from compare import get_rows, results, sample

rows = get_rows(results/"comparison.csv")
assert len({(r['model'],r['matrix'],r['estimator']) for r in rows}) == len(rows)
assert len(rows) == 156
assert len(set(r['model'] for r in rows)) == 12
assert all(r['repeat_same']=='True' for r in rows)
for group in sample:
    for method in ('ww','sharp_mp'):
        assert (results/group/f'{method}_1.csv').read_bytes()==(results/group/f'{method}_2.csv').read_bytes()
print('Every repeat produced byte-identical tables')
print(Counter((r['archive_status'],r['analyze_status']) for r in rows))
print(Counter((r['archive_paired'],r['analyze_paired']) for r in rows if r['estimator']=='Slope MP'))
for name,select in [('all',rows),('Qwen & Kimi',[r for r in rows if r['model'].startswith(('q','kimi'))]),('language models',[r for r in rows if r['model'].startswith(('q','kimi','transformer'))])]:
    for method in ['WWFit','Slope MP']:
        cohort=[r for r in select if r['estimator']==method and r['abs_delta']]
        diff=[float(r['abs_delta']) for r in cohort]
        print(name,method,len(cohort),'exact',sum(r['alpha_exact']=='True' for r in cohort),
              '3dp',sum(r['same_3dp']=='True' for r in cohort),'max',max(diff),'median',statistics.median(diff),
              'k',sum(r['archive_k']==r['analyze_k'] for r in cohort))
        print('cutoff max abs diff',max(abs(float(r['archive_xmin'])-float(r['analyze_xmin'])) for r in cohort))
        print('max KS diff',max(abs(float(r['archive_ks'])-float(r['analyze_ks'])) for r in cohort))
        if method=='WWFit':
            print('WWFit max excluding DINOv2 block 0 K',max(float(r['abs_delta']) for r in cohort if (r['model'],r['matrix'])!=('dinov2','encoder.layer.0.attention.attention.key.weight')))
for r in rows:
    if r['abs_delta'] and (r['same_3dp']=='False' or r['archive_k']!=r['analyze_k'] or r['archive_h']!=r['analyze_h']):
        print('Exception',*[r[k] for k in ['model','matrix','estimator','archive_alpha','analyze_alpha','archive_k','analyze_k','archive_h','analyze_h']])
print("Largest spectral discrepancy",max(float(r["esd_max_error_over_lambda_max"]) for r in rows))
if not (results/"controls.csv").exists():
    print("Fixed-input control tables unavailable")
    raise SystemExit(0)
ctrl = {(r['model'],r['matrix'],r['spectrum'],r['package'],r['floor']): r for r in get_rows(results/"controls.csv")}
assert len(ctrl)==len(rows)*3
counter=Counter()
for r in rows:
    key=(r['model'],r['matrix'])
    package='ww' if r['estimator']=='WWFit' else 'sharp_mp'
    for tag,spec in [('archive','Gram'),('analyze','SVD')]:
        rule='relative' if package=='ww' and tag=='archive' else 'default'
        c=ctrl[key+(spec,package,rule)]
        ok=r[tag+'_status'] in ('ok','success')
        assert ok==(c['status']=='success'), (tag,key,c)
        if ok:
            for k in ['alpha','xmin','k','D']:
                a=float(r[tag+'_'+('ks' if k=='D' else k)])
                b=float(c[k])
                counter[tag,package,k,a==b]+=1
                if a!=b: print("Control mismatch",tag,package,key,k,a,b)
        if package=='ww':
            lo=ctrl[key+(spec,package,'relative')]
            hi=ctrl[key+(spec,package,'default')]
            if lo['k']!=hi['k']:
                print('Floor changes tail',key,spec,lo['alpha'],lo['k'],hi['alpha'],hi['k'])
print(counter)
