import numpy as np
from cutoffs import vector_stats, fixed_rank_mle, vector_cutoff
from silverstein_profile import ad_per_point, discrepancy

def test_exact_mle():
    x=np.array([20.,10.,5.,1.])
    r=fixed_rank_mle(x,3)
    assert r['cutoff']==5. and r['k']==3
    assert np.isclose(r['alpha'],1+3/np.log(8))
def test_vector_metrics():
    stats=vector_stats(np.array([[1.,0.,0.,0.],[.5,.5,.5,.5]]))
    assert np.isclose(stats[0,0],0) and np.isclose(stats[1,0],1)
    assert np.all(stats[0]<stats[1])
def test_ad_and_windows():
    n=128; p=(np.arange(n)+.5)/n
    assert ad_per_point(p)<ad_per_point(p**2)
    d=discrepancy(p,[19,27,28]); assert [r['strict_exceedances'] for r in d['tail_windows']]==[18,26,27]
    assert np.isfinite(d['joint_ad'])
def test_zero_matrix_rejected():
    try:vector_cutoff(np.zeros((32,32)))
    except ValueError:return
    raise AssertionError('Zero matrix silently accepted')
