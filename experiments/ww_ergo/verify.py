"""Independently check the per-layer export against full-precision public API output."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from numpy import load

HERE = Path(__file__).resolve().parent


def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def verify():
    fits = rows(HERE/'results'/'fits.csv')
    assert len(fits)==128 and {(r['role'],int(r['block'])) for r in fits}=={(role,i) for role in 'KQ' for i in range(64)}
    for r in fits:
        i,role=int(r['block']),r['role']
        assert r['attention']==('global' if (i+1)%4==0 else 'local')
        assert int(r['columns'])==8192 and int(r['rows'])==(1024 if role=='K' else 8192)
        p=HERE/'raw'/f'block_{i:02d}'
        meta=json.loads((p/'provenance.json').read_text())
        assert meta['tensor']==r['source_weight']
        assert meta[role.lower()+'_sha256']==r['slice_sha256']
        with load(p/'spectra.npz',allow_pickle=False) as saved:
            x=saved[role].tolist()
        assert math.isclose(math.fsum(x),float(r['trace']),rel_tol=1e-12)
        valid=True
        for pkg,key in [('ww','ww'),('sharp_mp','slope')]:
            (src,)=(d for d in rows(p/(pkg+'.csv')) if d['name']==f'layers.{i}.attention.{role.lower()}_proj')
            if src['status']!='success':
                assert not r[key+'_alpha']
                valid=False
                continue
            assert float(src['alpha']).hex()==float(r[key+'_alpha']).hex()
            assert int(src['num_pl_spikes'])==int(r[key+'_k'])
            if pkg=='sharp_mp':
                boundary=max(float(src['xmin']),float(src['sharp_mp_bulk_mean'])*(1+math.sqrt(float(src['sharp_mp_q'])))**2)
                assert math.isclose(float(r['slope_cutoff']),boundary,rel_tol=1e-12)
                assert sum(z>=boundary for z in x)==int(r['slope_h'])
                valid=valid and int(r['slope_h'])>=10 and int(r['slope_k'])>=1
        assert (r['paired']=='True')==valid
        if r['common_n']:
            c=max(float(r['slope_cutoff']),float(r['ww_cutoff']))
            y=[v for v in x if v>=c]
            assert len(y)==int(r['common_n'])
            if len(y)>=10:
                for key in ['ww','slope']:
                    a=float(r[key+'_alpha'])
                    errors=[math.log((len(y)-j-.5)/len(y))+(a-1)*math.log(v/c) for j,v in enumerate(y)]
                    assert math.isclose(math.sqrt(mean(e*e for e in errors)),float(r[key+'_common_log_rmse']),rel_tol=1e-10)
    summary=rows(HERE/'results'/'summary.csv')
    assert len(summary)==6
    for r in summary:
        d=[v for v in fits if v['role']==r['role'] and r['attention'] in ['all',v['attention']]]
        b=[v for v in d if v['paired']=='True']
        assert len(b)==int(r['paired']) and len(d)==int(r['total'])
        for key in ['ww','slope']:
            a=[float(v[key+'_alpha']) for v in b]
            assert math.isclose(mean(a),float(r[key+'_mean']),rel_tol=1e-12)
            assert math.isclose(stdev(a),float(r[key+'_sd']),rel_tol=1e-12)
    print('Verified 128 projection records, native fit values, eligibility, common-tail RMSEs and all six summaries.')


if __name__=='__main__':
    verify()
