"""Paired diagnostic on archived Modern-29M, seed 42, step 43452.
Run with WeightWatcher at the SHA below, NumPy 2.3.5, SciPy 1.17.0.
Only the 3 CPU estimator modules (matching git blob IDs) are required.
No new weight training. Each control changes one option in the default fit.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import csv,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy
from weightwatcher import WW_silverstein as ss, WW_sharp_mp as mp, WW_fit_backends as fb
SHA='13301de90abbefe97aafc47989fe060d699aea3b'
HERE=Path(__file__).resolve().parent
for module,expected in [(ss,'106fac28e9a5cf6445df6493b644f66d0cd6c2e3'),(mp,'5f0246da1fb33c9d004fffa6a1e6f47e63443665'),(fb,'1046f64102f824cd123f1498a16d88f9ada64bfd')]:
    b=Path(module.__file__).read_bytes()
    assert hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==expected
data=HERE.parent/'data'
configs={'default':{},'single':dict(init={'local_search':False}),'center_2.4':dict(init={'alpha':2.4}),'fixed':dict(fix_alpha=True)}
def run(task):
    name,mode=task
    with np.load(data/'spectra.npz') as z: x=z[name].copy()
    shape=(len(x),384)
    assert len(x)==(384 if name.endswith('Q') else 128)
    y,rank=ss._rank_profile(x,0)
    assert rank['excluded_modes']==0
    fit=mp.fit_sharp_mp(y,shape,backend='cpu')
    assert fit['converged']
    u=max(fit['tail_onset'],fit['bulk_mean']*(1+np.sqrt(fit['q']))**2)
    row=dict(matrix=name,variant=mode,stage1_alpha=fit['alpha'],stage1_onset=fit['tail_onset'],
             threshold=u,n_test=int((x>=u).sum()),stage1_scale=fit['bulk_mean'],stage1_weight=fit['tail_weight'])
    try:
        r=ss.fit_silverstein(x,shape,backend='cpu',**configs[mode])
        status='ok'
        assert r['converged']
        if mode=='fixed':assert np.isclose(r['alpha'],fit['alpha'])
    except ss.NoValidStarts as e:
        r=e.diagnostics
        status='boundary' if r.get('alpha_at_bound') else 'unresolved'
    assert np.isclose(r['init_raw'],2.4 if mode=='center_2.4' else fit['alpha'])
    row['status']=status
    for key in ('init_raw','alpha_center','fraction_center','scale_center','onset_ratio_center','n_starts','n_valid_starts','alpha_init','fraction_init','scale_init','onset_ratio_init','alpha','population_onset','population_fraction','k','empirical_cutoff','tail_count','tail_ks','cdf_ks','cdf_rmse','cost','alpha_spread'):
        row[key]=r.get(key)
    print(name,mode,status,row['alpha'],flush=True)
    return row
if __name__=='__main__':
    print(sys.version, np.__version__, scipy.__version__,SHA)
    tasks=[(f'L{i}_{p}',mode) for i in range(6) for p in ['K','Q'] for mode in configs]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS','6'))) as pool:
        rows=list(pool.map(run,tasks))
    with (HERE/'stage_results.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
