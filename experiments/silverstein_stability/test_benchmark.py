"""Unit, parity, rank-screen, synthetic calibration and input tests."""
from pathlib import Path

import numpy as np
import pytest

from estimators import eligibility, fit, ww, forward, seeds, VARIANTS
from run import cases, stress
from ss_synthetic import reference_cdf, reference_spectrum, sample_spectrum


@pytest.mark.parametrize('c', [1., .25, .10, .0625, .00763])
@pytest.mark.parametrize('a', [1.081, 1.5, 2.4, 6.49])
@pytest.mark.parametrize('refined', [False, True])
def test_cpu_forward_matches_ww(c, a, refined):
    tau, w = ww._population(np.array([a, .25, -.5, .7]), np)
    z, f, ok = ww._forward(tau,w,c,np,refine_bulk=refined)
    z1, f1, ok1 = forward(tau,w,c,refined)
    assert ok == ok1
    np.testing.assert_allclose(z1,z,atol=2e-12,rtol=3e-13)
    np.testing.assert_allclose(f1,f,atol=2e-11,rtol=3e-13)


@pytest.mark.parametrize('objective', ['cdf', 'joint'])
@pytest.mark.parametrize('a', [1.5, 2.4])
def test_fit_matches_pinned_reference(objective,a):
    y = np.geomspace(.1, 20., 96)
    result = fit(y, 384, objective, a)
    ref = ww.fit_silverstein(y, (96, 384), alpha_init=a, objective=objective)
    assert result['alpha'] == pytest.approx(ref['alpha'], abs=2e-5)
    assert result['native_ks'] == pytest.approx(ref['cdf_ks'], abs=2e-6)
    assert (result['status']=='ok') == (ref['n_valid_starts']==1)


def test_analytic_square_mp():
    z, f = reference_cdf([1.],[1.],1.)
    x = np.linspace(0.,4.,1001)
    t = np.arcsin(np.sqrt(x)/2)
    np.testing.assert_allclose(np.interp(x,z,f,left=0,right=1),
                               (2*t+np.sin(2*t))/np.pi, atol=2e-5)


def test_seeds_and_fallback():
    y = reference_spectrum(256,1024,2.)
    starts = seeds(y,1024)
    for method in ('sharp_mp','mle'):
        assert starts[method] == pytest.approx(ww._data_start(method,y,1024,'cpu')[1])
    assert fit(y,1024,'cdf',None)['status'] == 'no_seed'
    assert abs(fit(y,1024,'cdf',2.4)['alpha']-2.) < .02
    assert fit(y,1024,'cdf',9.)['clipped']


def test_rank_guards_and_dimensions():
    assert eligibility(np.zeros(10),10,100) == 'fewer_than_20_modes'
    assert eligibility(np.geomspace(1e-12,1,48),48,48) == 'unresolved_rank'
    assert eligibility(np.geomspace(2e-12,1,48),48,48) == 'eligible'
    with pytest.raises(ValueError):
        eligibility(np.ones(10),20,100)


def test_small_aspect_does_not_change_grid():
    y = sample_spectrum(64,1024,'pareto',4,alpha=2.)
    assert fit(y,1024,'cdf',2.4)['alpha'] == fit(y,1024,'cdf_coarse',2.4)['alpha']


def test_candidates():
    y = sample_spectrum(128,512,'pareto',22,alpha=2.5)
    for variant in VARIANTS:
        r = fit(y,512,variant,2.4)
        assert r['status'] in ('ok','tiny_tail','nonconverged') and 0 <= r['ks'] <= 1
        assert r['rmse'] <= r['ks']


@pytest.mark.parametrize('dataset,total,eligible', [
    ('vgg',8,8),('setol',90,60),('ijepa2',193,133),('ijepa',193,150),('mlp',18,12),('mnist',30,20),('wiki103',43,43),('shakespeare',288,287)])
def test_archives(dataset,total,eligible):
    records = list(cases(dataset))
    assert len(records) == len(set(meta['case'] for meta,y in records)) == total
    assert sum(eligibility(y,meta['m'],meta['n'])=='eligible' for meta,y in records)==eligible
    if dataset == 'ijepa':
        assert any(stress(meta) and meta['case']=='ijepa_L31_mlp_down' for meta,y in records)


def test_missing_starts_do_not_improve_range_or_create_false_pairs():
    from compare import measure
    from estimators import LABELS, SEEDS
    rows = [dict(label=l, alpha=2., k=20, fraction=.25, bound=False,
                 status='no_seed' if l in ('sharp_mp','a1.5') else 'ok',
                 cost=1., ks=.01, rmse=.005) for l in LABELS + SEEDS]
    r = measure(rows,False)
    assert r['auto_source']=='mle' and np.isnan(r['paired_gap'])
    assert r['n_fixed']==7 and r['adverse'] and np.isnan(r['alpha_range'])
    assert r['best8_alpha']==2.
