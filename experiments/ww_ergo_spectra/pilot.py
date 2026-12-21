"""Regression controls before dispatching any large data pass."""
from spectra import *
from collections import Counter
import weightwatcher

def main():
    mats=planned()
    vv=vectors()
    assert len(mats)==32640 and sum(m['kind']=='weight' for m in mats)==32577
    parts=Counter(group(m) for m in mats+vv)
    assert set(parts)==set(range(144)) and all(parts[i]==256 for i in range(126))
    assert len(splitrows())==192
    assert sum(m['hi']-m['lo'] for m in mats)==2215653670912
    print('Inventory:',len(mats),'matrices and tables,',len(vv),'vectors',flush=True)
    rng=np.random.default_rng(7)
    for shape in [(240,128),(128,240),(128,128)]:
        a=rng.standard_normal(shape)
        if shape[0]<shape[1]: a=a.T
        x,_,_=gram(np.array_split(a,5),min(shape))
        np.testing.assert_allclose(x,np.linalg.svd(a,compute_uv=False)[::-1]**2,rtol=1.e-9,atol=1.e-10)
    ww=weightwatcher.WeightWatcher()
    root=ROOT.parent/'ww_ergo'/'raw'/'block_01'
    with np.load(root/'spectra.npz') as arc:
        for role in ('K','Q'):
            m={'M':len(arc[role]),'N':8192}
            d=metrics(ww,np.sort(arc[role]),m)
            for p,method in [('mle','ww'),('slope','sharp_mp')]:
                with (root/(method+'.csv')).open() as fin:
                    old=next(q for q in csv.DictReader(fin) if q['name'].endswith('.'+role.lower()+'_proj'))
                assert d[p+'_status']==old['status']=='success',(role,p,d)
                assert math.isclose(d[p+'_alpha'],float(old['alpha']),rel_tol=1.e-6),(role,p,d)
                assert d[p+'_k']==int(old['num_pl_spikes'])
            print('Archived direct API agreement',role,d['mle_alpha'],d['slope_alpha'],flush=True)
    tests=[m for m in mats if m['block']==1 and (m['role'] in ('gate','norm') or
                        (m['expert']==96 and m['role'] in ('ed','eu')))]
    assert len(tests)==4
    run(tests+[vv[0]],'pilot',Path('controls'))
    rows=[json.loads(l) for l in Path('controls/pilot.jsonl').read_text().splitlines()]
    with (ck.BASE/'expert_audit'/'recheck.csv').open() as f:
        old={r['projection']:r for r in csv.DictReader(f)}
    for row in rows:
        if row['role'] not in ('ed','eu'): continue
        original=old[row['name']]
        assert row['sha256']==original['sha256']
        for field,ref in [('lambda_max','lambda_max'),('norm','trace'),('mle_alpha','alpha_WWFit')]:
            assert math.isclose(row[field],float(original[ref]),rel_tol=1.e-6),(field,row,original)
        print('Native expert match',row['name'],row['mle_alpha'],row['slope_alpha'],flush=True)
    assert any(r['role'] in ('ed','eu') and r['slope_status']=='success' for r in rows)
    print('Pilot passed. No trap count was recomputed.')

if __name__=='__main__': main()
