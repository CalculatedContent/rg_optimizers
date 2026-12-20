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
    plan=json.loads((HERE/'plan.json').read_text())
    expected={(k,int(i),r) for k,spec in plan.items() for i in spec['blocks']
              for r in (['QA','QB','KV'] if k=='intellect' else ['Q','K'])}
    assert len(fits)==537 and {(r['key'],int(r['block']),r['role']) for r in fits}==expected
    for r in fits:
        i,role=int(r['block']),r['role']
        spec=plan[r['key']]
        assert r['attention']==spec['blocks'][str(i)]['type']
        assert r['repo']==spec['repo'] and r['revision']==spec['rev']
        p=HERE/'raw'/r['key']/f'{i:02d}'
        meta=json.loads((p/'meta.json').read_text())
        proj=meta['projections'][role]
        assert proj['sha256']==r['slice_sha256'] and proj['shape']==[int(r['rows']),int(r['columns'])]
        assert meta['sources'][proj['source']]['tensor']==r['source_weight']
        with load(p/'spectra.npz',allow_pickle=False) as saved:
            x=saved[role].tolist()
        assert math.isclose(math.fsum(x),float(r['trace']),rel_tol=1e-12)
        valid=True
        for pkg,key in [('ww','ww'),('sharp_mp','slope')]:
            (src,)=rows(p/f'{role}_{pkg}.csv')
            assert src['name']==r['module'] and int(src['layer_id'])==proj['id']
            assert (src['status']=='success')==(r[key+'_status']=='ok')
            if src['status']!='success':
                assert not r[key+'_alpha']
                valid=False
                continue
            assert float(src['alpha']).hex()==float(r[key+'_alpha']).hex()
            assert int(src['num_pl_spikes'])==int(r[key+'_k'])
            if pkg=='sharp_mp':
                assert r['slope_at_bound']==src['sharp_mp_alpha_at_bound']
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
    assert len(summary)==13 and sum(int(r['total']) for r in summary)==537
    for r in summary:
        d=[v for v in fits if all(v[q]==r[q] for q in ('key','group','role'))]
        b=[v for v in d if v['paired']=='True']
        assert len(b)==int(r['paired']) and len(d)==int(r['total'])
        for key in ['ww','slope']:
            a=[float(v[key+'_alpha']) for v in b]
            if not a: continue
            assert math.isclose(mean(a),float(r[key+'_mean']),rel_tol=1e-12)
            if len(a)>1: assert math.isclose(stdev(a),float(r[key+'_sd']),rel_tol=1e-12)
    print('Verified 537 projection records, native fit values, eligibility, common-tail RMSEs and all 13 summaries.')


if __name__=='__main__':
    verify()
