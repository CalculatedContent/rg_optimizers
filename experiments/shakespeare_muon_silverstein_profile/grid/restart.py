"""Optional stage two. Pass each grid winner through the public 0.9.3 CDF fit."""
import csv,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from bank import N,ss,forward
from search import RULES,scores,save
X=json.loads(Path('spectra.json').read_text())

def refit(row):
    x=np.array(X[row['matrix']])
    start=dict(alpha=float(row['alpha']),fraction=int(row['k'])/N,scale=float(row['scale']),
               onset_ratio=float(row['ratio']),local_search=False)
    out=dict(matrix=row['matrix'],rule=row['rule'],start_alpha=start['alpha'],start_k=row['k'],
             status='ok',alpha='',k='',onset='',**{m:'' for m in RULES})
    try:
        fit=ss.fit_silverstein(x,(N,N),init=start,fix_alpha=False,objective='cdf')
    except ss.NoValidStarts as exc:
        out['status']='unresolved_bound' if exc.diagnostics.get('alpha_at_bound') else 'unresolved_starts'
        return out
    assert fit['init_source']=='explicit' and not fit['alpha_fixed'] and fit['n_starts']==1
    z,F=forward((fit['alpha'],N*fit['population_fraction'],fit['population_onset_ratio']))
    p=np.interp(x/fit['population_scale'],z,F,left=0.,right=1.)
    out.update(alpha=fit['alpha'],k=fit['k'],onset=fit['population_onset'],**dict(zip(RULES,scores(p))))
    return out

if __name__=='__main__':
    with open('results/winners.csv') as f:
        rows=[r for r in csv.DictReader(f) if r['family']=='Pareto']
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        save('restart.csv',list(pool.map(refit,rows)))
