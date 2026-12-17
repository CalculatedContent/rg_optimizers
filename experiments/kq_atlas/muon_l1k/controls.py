"""Square Gaussian reference. Normalize each control by its own mean eigenvalue."""
from diagnose import *
import pandas as pd
def mp(z):
    u=np.sqrt(np.clip(z/4,0,1))
    return (2/np.pi)*(np.arcsin(u)+u*np.sqrt(1-u*u))
def hill(y,h):
    return 1/np.mean(np.log(y[...,-h:]/y[...,[-h-1]]),axis=-1)+1
def stats(y):
    F=mp(y/np.mean(y,axis=-1,keepdims=True))
    return dict(edge_ratio=y[...,-1]/np.mean(y,axis=-1)/4,alpha13=hill(y,13),alpha64=hill(y,64),
        KS=np.max(abs(F-(np.arange(128)+.5)/128),axis=-1)+.5/128)
if __name__=='__main__':
    rng=np.random.default_rng(93017)
    results=[]
    for _ in range(200):
        W=rng.normal(size=(50,128,128))
        results.append(pd.DataFrame(stats(np.linalg.eigvalsh(W@W.transpose(0,2,1)))))
    df=pd.concat(results,ignore_index=True)
    df.to_csv(OUT/'controls.csv',index=False)
    real=stats(x)
    print(real,df.quantile([.025,.5,.975]),(df>=real).sum())
