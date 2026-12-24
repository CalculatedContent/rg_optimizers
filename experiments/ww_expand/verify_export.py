"""Verify the exported CSVs against the source ledgers and spectra, without a model download."""
from pathlib import Path
import hashlib, json, zipfile, math, gc
import numpy as np
import pandas as pd

def run():
    p=Path("export")
    summary=json.loads(Path("tables/audit.json").read_text())
    read=lambda name:pd.read_csv(p/(name+'.csv'),float_precision='round_trip',low_memory=False)
    x=read("checkpoints").set_index('uid',verify_integrity=True)
    series=read("series")
    assert len(x)==x.weights_sha256.nunique()==summary['checkpoints']
    assert x.step.gt(0).all()
    assert x.ppl.count()==summary['scored'] and x.ppl.dropna().gt(0).all()
    assert series.measured.sum()==len(x) and series.scored.sum()==x.ppl.count()
    assert x.groupby('trajectory').ppl.count().gt(0).sum()==summary['scored_series']
    rows=x[x.batch.eq('fresh')];assert len(rows)==summary['fresh']==summary['fresh_planned']
    patch=x[x.family.eq('Pico')]
    assert len(patch)==summary['pico_repeated']
    for subset,prefix in [(rows,''),(patch,'pico_')]:
        for (name,pack),group in subset.groupby([prefix+'source',prefix+'raw_pack']):
            with zipfile.ZipFile(Path('archive/expanded')/name/pack) as z:
                assert set(z.namelist())==set(group[prefix+'raw_file'])
                for fname,expected in zip(group[prefix+'raw_file'],group[prefix+'raw_sha256']):
                    assert hashlib.sha256(z.read(fname)).hexdigest()==expected
    for row in x[x.eval_corpus.eq('WikiText-2 validation')].itertuples():
        totals=json.loads(row.nll_windows)
        assert len(totals)==16
        assert math.isclose(math.exp(math.fsum(totals)/row.targets),row.ppl,rel_tol=1e-12)
    poly=rows[rows.family.eq('PolyPythias')]
    sizes=[14,31,70,160,410]
    steps=[1000,5000,10000,25000,50000,80000,110000,143000]
    assert len(poly)==5*9*8
    assert set(zip(poly.pythia_size_M,poly.replicate_label.astype(int),poly.step))=={(m,r,s) for m in sizes for r in range(1,10) for s in steps}
    assert x[x.model.eq('ettin-decoder-17m')].shape[0]==200
    assert x[x.family.eq('TinyStories Qwen3')].shape[0]==51
    fits=read('matrix_fits')
    t=read('rg_observables')
    assert len(fits)==summary['projection_attempts'] and fits.valid.sum()==summary['valid']
    assert fits.uid.isin(x.index).all() and set(fits.uid)==set(x.index)
    assert fits.ppl.isna().equals(fits.family.eq("GoLLeM"))
    np.testing.assert_allclose(fits.ppl,fits.uid.map(x.ppl),rtol=1e-12,equal_nan=True)
    assert len(t)==8*len(x) and not t.duplicated(['uid','estimator','projection_set']).any()
    assert t.complete_product_exponent.notna().equals(t.complete)
    assert t.mean_alpha.notna().equals(t.valid.gt(0))
    assert t.complete.eq(t.valid.eq(t.total)).all()
    for scope,roles in [('K',['K']),('Q',['Q']),('KQ',['K','Q']),('block',list(fits.role.unique()))]:
        v=fits[fits.role.isin(roles)]
        a=v.groupby(['uid','estimator']).alpha.agg(['sum','count','size','mean'])
        b=t[t.projection_set.eq(scope)].set_index(['uid','estimator']).loc[a.index]
        np.testing.assert_allclose(a['mean'],b.mean_alpha,rtol=1e-13,equal_nan=True)
        np.testing.assert_allclose(2*a['count']-a['sum'],b.valid_product_exponent.fillna(0),atol=1e-11)
        assert a['count'].equals(b.valid) and a['size'].equals(b.total)
    q=t[(t.trajectory=='pythia-31m')&(t.step==142000)&(t.estimator=='slope_mp')].set_index('projection_set')
    np.testing.assert_allclose([q.at['KQ','mean_alpha'],q.at['KQ','alpha_C_k_over_M']],[2.202933324684535,2.0016286324241785],rtol=1e-12)
    assert q.at['block','valid']==35 and q.at['block','total']==36 and not q.at['block','complete']
    print('Verified source packs, plan, scores, matrix counts, arithmetic means and product exponents.',flush=True)
if __name__=='__main__':run()
