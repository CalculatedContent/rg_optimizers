"""Standalone, deterministic checks. First run fit.py in grid/."""
from assess import load
from fit import diag,grid_mp,grid_mle,RULES,EXTRA,compile_cpp
from cases import baseline,cases,mp,OUT
import numpy as np
import pandas as pd

def test_scores():
    compile_cpp()
    i=0
    for job in cases():
        label,x,*_=job
        if label not in ['K1','Q0','mid:MP:0','add:overlap:0']:continue
        y=x[x>1e-12*x.max()]
        tag,native,s,alpha,ds=baseline(job)
        m=grid_mle(y,alpha)
        for j,(u,a) in enumerate(zip(y[:-10],alpha)):
            p=-np.expm1((1.-a)*np.log(y[j+1:]/u))
            scores=diag(p)
            assert np.allclose(m[j],[scores[k] for k in RULES+EXTRA],atol=5e-8,rtol=2e-5)
        pars,l=grid_mp(y,s)
        b=mp.mp_values(y,s['q'],s['bulk_mean'])[0]
        for j,(a,u,pi) in enumerate(pars):
            p=(1-pi)*b+pi*mp.tail_values(y,'sharp',a,u,1.)[0]
            scores=diag(p)
            assert np.allclose(l[j],[scores[k] for k in RULES],atol=5e-8,rtol=2e-5)
        print('NumPy reference matches',label,len(m),'MLE cutoffs and',len(pars),'fixed-bulk shapes')
        i+=1
    assert i==4

def test_outputs():
    z=load()
    assert z.label.nunique()==1992
    assert (z.query('suite=="real"').groupby('method').size()==1768).all()
    assert z.query('suite=="real" and n<20 and status=="ok"').method.unique().tolist()==['MLE_native']
    ok=z[z.status=='ok']
    assert (ok.alpha>1).all() and (ok.xmin>0).all()
    assert (ok['rank']<=ok.usable).all() and (ok['rank']>=0).all()
    w=ok.query('family=="Slope" and rule=="native"').set_index('label')
    assert (w['rank']<=w.posterior).all()
    for r in RULES:
        v=ok.query('family=="Slope" and rule==@r').set_index('label')
        assert (v.loss<=w.loc[v.index,r]+5e-7).all()
    # Archived WWFit checks for 8 spectra, not external data prerequisites.
    native=ok.query('method=="MLE_native"').set_index('label')
    assert np.isclose(native.loc['K1','alpha'],9.074,atol=.0006)
    assert np.isclose(w.loc['K1','alpha'],1.153,atol=.001)
    assert np.isclose(w.loc['Q0','alpha'],1.904,atol=.001)
    print('Native fixtures and complete output checks passed')
if __name__=='__main__':
    test_scores()
    test_outputs()
