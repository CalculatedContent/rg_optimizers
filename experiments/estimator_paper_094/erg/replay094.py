"""Paired geometric ERG tests on immutable checkpoints. No prior fit is loaded."""
from pathlib import Path
import sys
import numpy as np
import weightwatcher
from weightwatcher import WW_sharp_mp as mp

root = Path("experiments").resolve()
cpu = root / "estimator_paper_cpu"
sys.path[:0] = [str(cpu), str(cpu / "conference"), str(root / "estimator_paper_localization")]
import run
import diagnostics
import replay
import functional

# Pin the unchanged rank estimators and the validation protocols independently
# of any population model. Never convert a population fraction to a rank.
assert weightwatcher.__version__ == '0.9.3'
METHODS = ('MLE_KS10', 'WW_original', 'Slope_MP')
run.METHODS = diagnostics.METHODS = functional.METHODS = METHODS


def analyze(w, meta, out, eval_matrix=None, profiles=None):
    """Isolate one layer per evaluation and cache equal interventions."""
    out.mkdir(parents=True, exist_ok=True)
    m,n = sorted(w.shape)
    info = dict(meta, m=m, n=n)
    assert m >= 20
    if profiles is None:
        x,left,right,svd = diagnostics.exact_profiles(w)
    else:
        x,left,right = profiles
        svd = None
    for side,stats in [('u',left),('v',right)]:
        for j,eig in enumerate(x):
            run.write(out/'vectors.jsonl', dict(info, side=side, mode=j, eigenvalue=eig,
                                               **{k:v[j] for k,v in stats.items()}))
    choices = {'full':range(m)}
    old = mp.frobenius_erg(x, m)['num_ERG_spikes_old']
    if np.isfinite(old):
        choices['arithmetic'] = range(int(old))
    for name in METHODS:
        row = run.evaluate(x,w.shape,name,info)
        if row['status']=='ok' and row.get('ids'):
            ids = sorted(map(int,row['ids']))
            k = len(ids)
            assert k == row['k'] and min(ids) >= 0 and max(ids) < m
            row['is_prefix'] = ids == list(range(k))
            choices[name+'_native'] = ids
            choices[name+'_start'] = range(k)
            if np.isfinite(row.get('erg_new_rank', np.nan)):
                choices[name+'_geometric'] = range(int(row['erg_new_rank']))
            if name=='Slope_MP':
                edge = row['bulk_mean']*(1+np.sqrt(row['q']))**2
                row['test_threshold'] = max(edge,row['onset'])
                row['k_test'] = int(np.sum(x>=row['test_threshold']))
                choices['clean_edge'] = range(row['k_test'])
                # Fixed budget control never uses the labels.
                choices['Slope_MP_plus_one'] = range(min(k+1,m))
        run.write(out/'fits.jsonl',row)
    if eval_matrix is None:
        return
    u,s,v = svd
    cache = {}
    for method,ids in choices.items():
        key = tuple(ids)
        idx = np.asarray(key,dtype=int)
        if key not in cache:
            new = ((u[:,idx]*s[idx])@v[idx]).astype(w.dtype) if key else np.zeros_like(w)
            cache[key] = eval_matrix(new)
        scores = cache[key]
        if method=='full':
            assert scores['validation_pass'] and scores['validation']['agreement']>=.9999
        run.write(out/'interventions.jsonl',dict(info, method=method, rank=len(key),
                  ids=list(key), retained_energy=float(x[idx].sum()/x.sum()), **scores))
    print(info['cohort'],info['checkpoint'],info['layer'],len(cache),'unique reconstructions',flush=True)


if __name__ == '__main__':
    mode = sys.argv.pop(1)
    if mode=='smoke':
        diagnostics.selftest()
        w=np.random.default_rng(123).normal(size=(32,64))
        w[:12]*=np.geomspace(12,2,12)[:,None]
        out=Path('results/test')
        analyze(w,dict(cohort='smoke',checkpoint='smoke',layer='example'),out,
                lambda new: dict(validation_pass=True, validation=dict(agreement=1.)))
        rows={r['method']:r for r in replay.read_jsonl(out/'fits.jsonl')}
        print({n:r.get('status') for n,r in rows.items()})
        assert set(rows)==set(METHODS) and all(r['status']=='ok' for r in rows.values())
        assert rows['MLE_KS10']['erg_new_gap']==1
    elif mode=='sweep':
        functional.main()
    elif mode=='local':
        replay.analyze = analyze
        original = replay.mlp
        def evaluate(s,sets,meta,out,record):
            # The reported pass uses only validation. The test set stays descriptive.
            original(s,{k:sets[k] for k in ('validation','test')},meta,out,record)
        replay.mlp = evaluate
        replay.main()
    else:
        raise ValueError(mode)
