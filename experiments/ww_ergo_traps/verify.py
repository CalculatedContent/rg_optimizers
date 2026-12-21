"""Check each exported native measurement, the distinct seed sets and reported summaries."""
from pathlib import Path
from statistics import median
from math import isclose, sqrt, log
import csv, json
BASE=Path(__file__).resolve().parent

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def equivalent(a,b):
    if a=='' or b=='': return a==b
    return float(a).hex()==float(b).hex()

out=BASE/'results'
allrows=read(out/'shuffles.csv')
main=read(out/'diagnostics.csv')
groups=read(out/'summary.csv')
assert len(main)==128 and len(allrows)==392 and len(groups)==6
assert len({r['seed'] for r in allrows})==392
assert {(int(r['block']),r['role']) for r in main}=={(i,j) for i in range(64) for j in 'KQ'}
expected=json.loads((BASE/'expected.json').read_text())
for r in allrows:
    i,v,b=int(r['block']),r['role'],int(r['rep'])
    p=BASE/'raw'/f'block_{i:02d}'
    native,=read(p/f'{v}_{b}.csv')
    assert native['name']==f'layers.{i}.attention.{v.lower()}_proj'
    assert r['slice_sha256']==expected[str(i)][v.lower()+'_sha256']
    for f in ['rand_distance','rand_num_spikes','rand_W_scale','ww_softrank','max_rand_eval','rand_bulk_max',
              'ww_maxdist','lambda_max','ERG_gap_new','ERG_gap_old','stable_rank','rand_mp_softrank']:
        assert equivalent(r[f],native[f]),(i,v,b,f)
    if r['slope_status']=='success':
        assert equivalent(native['alpha'],r['slope_alpha'])
        for method in ['new','old']:
            if r['ERG_rank_'+method]:
                assert int(r['ERG_rank_'+method])-int(r['slope_k'])==int(r['ERG_gap_'+method])
    else: assert r['slope_alpha']==r['ERG_gap_new']==''
    assert int(r['num_traps'])==int(native['num_traps'])==int(native['rand_num_spikes'])>=0
    # Derive WW finite-size threshold directly in unscaled eigenvalue units.
    m,n=float(r['rows']),float(r['columns'])
    lam=float(r['rand_bulk_max'])
    scale=float(r['rand_W_scale'])
    cut=lam+(m/n)**.25*(lam/m)**(1./3.)/scale**(4./3.)
    assert isclose(cut,float(r['trap_threshold']),rel_tol=1.e-12)
    assert isclose(float(r['max_rand_eval'])/lam,float(r['rand_max_over_edge']),rel_tol=1.e-12)
    assert (float(r['max_rand_eval'])>cut)==(int(r['num_traps'])>0)
    assert 0<=float(r['rand_distance'])<=sqrt(log(2))
for r in main:
    i,v=int(r['block']),r['role']
    s=[t for t in allrows if int(t['block'])==i and t['role']==v]
    n=5 if v=='K' else (2 if i%16 in [9,15] else 1)
    assert sorted(int(t['rep']) for t in s)==list(range(n))
    first,=[t for t in s if t['rep']=='0']
    assert all(first[k]==r[k] for k in first)
    assert int(r['n_shuffles'])==n
    assert int(r['positive_shuffles'])==sum(int(t['num_traps'])>0 for t in s)
for g in groups:
    a=[r for r in main if r['role']==g['role'] and g['attention'] in ('all',r['attention'])]
    assert int(g['n'])==len(a)
    assert int(g['total_traps'])==sum(int(r['num_traps']) for r in a)
    assert int(g['layers_with_traps'])==sum(int(r['num_traps'])>0 for r in a)
    assert isclose(median(float(r['rand_distance']) for r in a),float(g['median_rand_distance']),abs_tol=1e-12)
    for method in ['new','old']:
        vals=[abs(int(r['ERG_gap_'+method])) for r in a if r['ERG_gap_new'] and r['ERG_gap_old']]
        assert len(vals)==int(g['n_gap']) and median(vals)==float(g['median_abs_gap_'+method])
print('Verified 392 shuffles, all 128 primary records, both role totals and the local/global breakdown.')
