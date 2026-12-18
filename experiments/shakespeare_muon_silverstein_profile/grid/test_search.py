import hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import kstest
from bank import forward,MODELS,N
from search import scores,ks,ad,WINDOWS,OFFSETS
from validate import ks_scale
from baselines import scan

def test_inputs():
    spectra=json.loads(Path('spectra.json').read_text())
    assert set(spectra)=={r+str(k) for r in 'KQ' for k in range(4)}
    assert hashlib.sha256(np.array(spectra['K1'],dtype='<f8').tobytes()).hexdigest()=='c5ed3eed0e3ed96b2bde28f273c30ff5ed47bee518fe86928908ec8472ac5ee3'
    assert len(MODELS)==len(set(MODELS))==4600 and len(OFFSETS)==55

def test_score():
    p=np.sort(np.random.default_rng(954).uniform(size=N))
    assert np.isclose(ks(p),kstest(p,'uniform').statistic)
    assert np.isclose(ad(p),-1-sum((2*i+1)*(np.log(p[i])+np.log1p(-p[-1-i])) for i in range(N))/N**2)
    def cond(h):
        u=p[-h-1]
        return kstest((p[-h:]-u)/(1-u),'uniform').statistic
    assert np.isclose(scores(p)[2],np.mean([cond(h) for h in WINDOWS]))
    p[-14:]=1.
    assert np.isfinite(scores(p)[:2]).all() and np.isinf(scores(p)[2:]).all()

def test_scale():
    z,F=forward((2.5,32,6.))
    x=np.interp((np.arange(N)+.5)/N,F,z)
    s,d=ks_scale(np.stack([x,7*x]),z,F)
    assert np.allclose(s,[1.,7.],atol=1e-7)
    assert np.allclose(d,.5/N,atol=1e-7)
    assert np.allclose(scores(np.interp(x,z,F)),scores(np.interp(x*7,7*z,F)))

def test_hill():
    x=np.array(json.loads(Path('spectra.json').read_text())['K1'])
    fits=scan(x)
    for h0,h,a in [(10,10,8.3401466),(11,25,4.29526)]:
        fit=min((r for r in fits if r['h']>=h0),key=lambda r:r['ks'])
        assert fit['h']==h and np.isclose(fit['alpha'],a)
        assert (x>fit['cutoff']).sum()==h
