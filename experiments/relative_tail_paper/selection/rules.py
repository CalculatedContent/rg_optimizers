"""Tail-only arithmetic averages; all share C = 1/(D+0.02)."""
import numpy as np
import pandas as pd
RULES={
 'sqrt_k':(.5,0), 'full_k':(1,0),
 'relative':(0,1), 'sqrt_relative':(0,.5),
 'confidence_only':(0,0), 'quarter_k':(.25,0), 'three_quarter_k':(.75,0),
 'quarter_relative':(0,.25),'three_quarter_relative':(0,.75),
 'balanced':(.5,.5), 'mostly_count':(.75,.25), 'light_blend':(.25,.25)}
def estimates(fits,keys):
    k,N,D=fits.k,fits.N,fits.D
    assert ((k>=1)&(k<=N)&(D>=0)&(D<=1)&np.isfinite(fits.alpha)).all()
    if fits.duplicated(keys+['layer']).any():raise ValueError('duplicate fit')
    columns={}
    for name,(p,q) in RULES.items():
        w=k**p*(k/N)**q/(D+.02)
        columns['w_'+name]=w
        columns['a_'+name]=w*fits.alpha
    g=pd.concat([fits[keys],pd.DataFrame(columns,index=fits.index)],axis=1).groupby(keys).sum()
    return pd.DataFrame({n:g['a_'+n]/g['w_'+n] for n in RULES}).reset_index()
