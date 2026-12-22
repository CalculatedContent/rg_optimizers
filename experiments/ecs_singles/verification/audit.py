"""Post-run checks on exported artifacts, without accessing the images."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def rows(folder, name):
    with (folder / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def audit(folder):
    spec = json.loads((folder / "frozen.json").read_text())
    for stem in ('weights','factors'):
        assert spec[stem + '_sha256'] == hashlib.sha256((folder/(stem+'.npz')).read_bytes()).hexdigest()
    table = rows(folder, 'results')
    by_id = {m['id']:m for m in spec['models']}
    raw = np.load(folder / 'predictions.npz')
    assert raw['predictions'].shape == (len(table),10000)
    assert len(table) == len(by_id)
    assert [r['id'] for r in table] == raw['ids'].tolist()
    targets = raw['y']
    assert targets.shape == (10000,) and set(targets) == set(range(10))
    errors = {}
    valid = rows(folder, "validation")
    eta = {}
    for key in set(r['key'] for r in valid):
        options = [r for r in valid if r['key']==key]
        best = min(options,key=lambda r:(int(r['validation_errors']), float(r['validation_ce']),float(r['eta'])))
        assert [r for r in options if r['chosen']=='1']==[best]
        eta[key] = float(best["eta"])
    factors = np.load(folder / "factors.npz")
    weights = np.load(folder / "weights.npz")
    total = sum(w.size for w in weights.values())
    assert total==269322
    for r,pred in zip(table,raw['predictions']):
        m = by_id[r['id']]
        errors[r['id']] = (pred!=targets).astype(int)
        assert int(r['errors'])==errors[r['id']].sum()
        assert float(r['error_pct'])==int(r['errors'])/100.
        size = total
        for layer in (1,2):
            key = m['fc'+str(layer)]
            if not key:
                continue
            assert eta[key]==m['eta'+str(layer)]
            L,R = factors[key+'_L'],factors[key+'_R']
            W = weights['arr_'+str(2*layer-2)]
            k=m['rank'+str(layer)]
            assert np.linalg.matrix_rank(L)==np.linalg.matrix_rank(R)==k
            np.testing.assert_allclose(R@R.T,np.eye(k),atol=1e-10,rtol=1e-10)
            size += L.size+R.size-W.size
        assert size==int(r['params'])
    for r in table:
        if r['svd_id']:
            d = errors[r['id']]-errors[r['svd_id']]
            assert int(r['wins_vs_svd'])==int((d<0).sum())
            assert int(r['losses_vs_svd'])==int((d>0).sum())
    occ=rows(folder,"occupations")
    for layer in ('FC1','FC2'):
        k=spec['fits'][layer]['posterior_k']
        assert spec['fits'][layer]['posterior_indices']==list(range(k))
        for rank in {int(r['rank']) for r in occ if r['layer']==layer}:
            group=[r for r in occ if r['layer']==layer and int(r['rank'])==rank]
            assert len(group)==256 and [int(g['index']) for g in group]==list(range(256))
            for method in ('svd','first','ccc'):
                v=np.array([float(r[method]) for r in group])
                assert v.min()>=0 and v.max()<=1+1e-11 and abs(v.sum()-rank)<1e-10
    diag=rows(folder,'diagnostics')
    for col in ('orthogonality_error','riccati_norm','exponential_error'):
        mx=max(float(r[col]) for r in diag)
        assert mx < 1e-8
        print(col,mx)
    print(folder,len(table),'models,',len(valid),'validation entries,',len(occ),'occupations, checks passed')


if __name__=="__main__":
    for folder in sys.argv[1:]:
        audit(Path(folder))
