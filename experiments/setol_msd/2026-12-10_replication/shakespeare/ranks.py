"""Calculate all ranks before any intervention.

MSD windows use the fitted continuous curve; alpha4 is a separate estimator.
For general aspect c, the phase correction enters through the companion resolvent.
"""
from model import *
from scan import ww
from weightwatcher_msd import analyze_esd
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

def layers(model):
    d={}
    for i in range(4):
        for j,key in enumerate("QKV"):
            d[key+str(i)]=(f'h.{i}.attn.c_attn',slice(128*j,128*(j+1)))
        for key,suffix in [('O','attn.c_proj'),('in','mlp.c_fc'),('out','mlp.c_proj')]:
            d[key+str(i)]=(f'h.{i}.'+suffix,slice(None))
    return d

def ranks():
    model=load_model(BASE/'final.npz')
    rows=[];profiles=[]
    for name,(key,select) in layers(model).items():
        w=model[key][select].astype(float)
        ev=np.linalg.svd(w,compute_uv=False)**2
        N,M=sorted(w.shape,reverse=True)
        h=np.log(ev/ev.mean())
        k_erg=int(np.flatnonzero(h.cumsum()<0)[0]+1)
        p=ww(ev[None,:])
        k_ww=int(p['k_clip'][0])
        u,z=analyze_esd(ev,N,M)
        a=u['msd_alpha4']
        k4,k5,k6=windows(u['msd_alpha_curve'],u['msd_fraction'],M/N,M)
        def raw(k):return 1+1/(h[:k].mean()-h[k-1]) if k>1 else np.nan
        rows.append(dict(name=name,role=name[:-1],block=int(name[-1]),N=N,M=M,
            a4=a,near=abs(a-2)<=.1,curve=u['msd_alpha_curve'],fraction=u['msd_fraction'],C2=u['msd_trace_2'],
            alpha_ww=p['clip'][0],k_ww=k_ww,n_clipped=int(p['dropped'][0]),k_erg=k_erg,
            gap=k_erg-k_ww,k4=k4,k5=k5,k6=k6,gap_k5=k_erg-k5,
            log_ww=h[:k_ww].mean(),log_k5=h[:k5].mean() if k5 else np.nan,log_erg=h[:k_erg].mean(),
            alpha_raw_ww=raw(k_ww),alpha_raw_k5=raw(k5),alpha_raw_erg=raw(k_erg)))
        profiles.append(pd.DataFrame(dict(name=name,k=np.arange(1,M+1),eigenvalue=ev,trace_log=h.cumsum(),log_mean=h.cumsum()/np.arange(1,M+1),trace_fraction=ev.cumsum()/ev.sum())))
    result=pd.DataFrame(rows)
    orig=pd.read_csv(BASE/'native_KQ.csv')
    for row in orig.itertuples():
        r=result[result.name==row.role+row.matrix.split('.')[2]].iloc[0]
        np.testing.assert_allclose([r.alpha_ww,r.k_ww,r.k_erg,r.gap],[row.alpha,row.num_pl_spikes,row.num_ERG_spikes,row.ERG_gap],atol=1e-5)
    assert result.set_index('name').loc[['K2','Q2'],'k5'].tolist()==[35,34]
    result.to_csv(BASE/'ranks.csv',index=False)
    pd.concat(profiles).to_csv(BASE/'esd.csv',index=False)
    print(result[['name','a4','near','alpha_ww','k_ww','n_clipped','k_erg','gap','k5','gap_k5','log_ww','log_k5']].round(4).to_string(index=False))
    return result
if __name__=='__main__':ranks()

