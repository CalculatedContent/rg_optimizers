"""Compare initializers in one process on the exact 964 spectra used in the interventions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k] = '1'

from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import sys
import pandas as pd
import numpy as np
from weightwatcher import WW_silverstein as ss, WW_sharp_mp as slope

keys=['cohort','checkpoint','layer']
pin='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
ss._ad_bank=lru_cache(maxsize=16)(ss._ad_bank.__wrapped__)


def get_inputs(base):
    assert (base/'real/ww_sha.txt').read_text().strip()==pin
    f=pd.read_csv(base/'real/fits.csv', low_memory=False, float_precision='round_trip')
    records=f[f.method.eq('Silverstein')].to_dict('records')
    vectors={}
    for path in sorted((base/'models').glob('real093-*.zip')):
        with ZipFile(path) as z:
            for l in z.open('diagnostics/vectors.jsonl'):
                item=json.loads(l)
                if item['side']=='u':
                    vectors.setdefault(tuple(item[key] for key in keys),[]).append(item['eigenvalue'])
    assert len(vectors)==len(records)==964
    jobs=[]
    for rec in records:
        x=sorted(vectors[tuple(rec[k] for k in keys)],reverse=True)
        x=np.array(x,dtype='<f8')
        assert len(x)==rec['m'] and hashlib.sha256(x.tobytes()).hexdigest()==rec['spectrum_sha256']
        jobs.append((rec,x))
    return jobs


def replay(job):
    record,x=job
    row={k:record[k] for k in keys+['m','n','family','checkpoint_sha256','spectrum_sha256']}
    for col in ['status','alpha','k','ks_test']:
        row[col+'_actions']=record[col]
    for label,kw in [('old',{}),('ad',{'init':'full_ad'})]:
        try:
            z=ss.fit_silverstein(x,(record['m'],record['n']),backend='cpu',**kw)
            assert z['converged'] and z['init_source']==('sharp_mp' if label=='old' else 'full_ad')
            if label=='ad':
                assert z['grid_candidates']==13300 and z['n_starts']==1
            row['status_'+label]='ok'
            for col in ['alpha','k','init_raw','population_onset','empirical_cutoff','cdf_ks']:
                row[col+'_'+label]=z[col]
            row['ks_test_'+label]=slope.selected_tail_ks(x[:z['k']],z['alpha'])
        except ss.NoValidStarts as exc:
            row['status_'+label]='bound' if exc.diagnostics.get('alpha_at_bound') else 'unresolved'
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            row['status_'+label]='unresolved'
            row['reason_'+label]=repr(exc)
    return row


if __name__=='__main__':
    assert hashlib.sha256(Path(ss.__file__).read_bytes()).hexdigest()=='52f9d24cf4fdd6067cfd0714fb08ff3a65d4241e4cb8251572fc63ff2bbeb44d'
    base=Path(sys.argv[1])
    jobs=get_inputs(base)
    print('Verified all 964 spectra',flush=True)
    for q in sorted({r['m']/r['n'] for r,x in jobs}):
        print('Preparing CDF grid',q,flush=True)
        ss._ad_bank(q)
    with ProcessPoolExecutor(max_workers=int(sys.argv[2]),mp_context=mp.get_context('fork')) as pool:
        rows=[]
        for i,r in enumerate(pool.map(replay,jobs),1):
            rows.append(r)
            if not i%100:
                print(i,flush=True)
    d=pd.DataFrame(rows)
    print(pd.crosstab(d.status_old,d.status_ad))
    print(pd.crosstab(d.status_actions,d.status_ad))
    (base/'paired').mkdir(exist_ok=True)
    d.to_csv(base/'paired'/'real_initializer_pairs.csv.gz',index=False)
