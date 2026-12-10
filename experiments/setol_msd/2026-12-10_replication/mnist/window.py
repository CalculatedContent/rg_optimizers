"""Approximate Pareto window from the fitted survival distribution."""
import numpy as np
from scipy.special import hyp2f1
from scipy.optimize import brentq
def windows(a,f,c,m=128,res=4096):
    b=a-1
    def pair(w):
        u=1/(1-w)
        h=-np.log(1-w)/w if abs(b-1)<1e-10 else hyp2f1(1.,b,b+1.,w)
        q=(1-f)*u+f*h
        return w*(1-c*q),1-c*q-c*(1-f)*w*u*u-c*f*b*(u-h),q
    if c==1:lower=.0001
    else:
        w0=brentq(lambda w:pair(w)[1],1e-7,.999999)
        lower=pair(w0)[0]*1.000001
    x=np.geomspace(lower,max(40,(f*1.e6)**(1/b)),res)
    w=x+1j*np.sqrt(x/(1-f/(b+1)))
    for _ in range(85):
        z,dz,q=pair(w)
        step=(z-x)/dz
        if np.max(abs(z/x-1))<3.e-13:break
        step*=np.minimum(1,.8*abs(w)/np.maximum(1e-30,abs(step)))
        mask=step.imag>.85*w.imag
        step[mask]*=(.85*w.imag[mask]/step[mask].imag)
        w-=step
    z,dz,q=pair(w)
    assert np.max(abs(z/x-1))<1.e-7,(a,f,c,np.max(abs(z/x-1)))
    s=(np.angle(w-1)+(1-c)/c*np.angle(w)-(1-1/b)*q.imag-(1-f)*(1./(1-w)).imag/b)/np.pi
    assert np.all(np.diff(s)<0) and s.min()>0 and s.max()>=1-1/m
    p=np.arange(1,m)/m
    u=np.exp(np.interp(np.log(p),np.log(s[::-1]),np.log(x[::-1])))
    dist=abs(np.minimum(1,s[None,:]/p[:,None])-np.minimum(1,(u[:,None]/x[None,:])**b)).max(axis=1)
    return [int((np.maximum.accumulate(dist)<=eps).sum()) for eps in [.04,.05,.06]]

