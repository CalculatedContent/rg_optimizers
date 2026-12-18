"""Research-only slope MP ablations. Run from this folder with the pinned WW 0.9.3 modules on PYTHONPATH."""
import csv,json,itertools,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from weightwatcher import WW_sharp_mp as mp

def AD(p):
    n=len(p)
    p=np.clip(p,1e-12,1-1e-12)
    return -1-np.dot(2*np.arange(n)+1,np.log(p)+np.log1p(-p[::-1]))/n**2

def KS(p):
    n=len(p)
    return np.max(np.abs(p-(np.arange(n)+.5)/n))+.5/n

def ad_residual(p,u):
    # AD/n minus its value at empirical midranks = 2 mean KL(u||p).
    # For least_squares with soft_l1 and f_scale=.5 the cost is
    # .25*(sqrt(1+4r^2)-1). Invert to get exactly 4*KL per point.
    p=np.clip(p,1e-12,1-1e-12)
    kl=np.maximum(0.,u*np.log1p((u-p)/p)+(1-u)*np.log1p((p-u)/(1-p)))
    return np.sign(p-u)*np.sqrt(8*kl*(1+8*kl))

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(job, extra=True):
    name,vals=job
    y=np.array(vals)
    norm=np.median(y)
    x=y/norm
    N=len(x)
    u=(np.arange(N)+.5)/N
    logx=np.log(x)
    logsu=np.log1p(-u)
    upper=u>=.5
    pairs=[(np.arange(N-w),np.arange(w,N)) for w in (8,16)]
    lo=np.array([np.log(.05*x[0]),.01,1.02,np.log(.1*x[0]),.0001])
    hi=np.array([np.log(2*x[-1]+1),1.,6.5,np.log(x[-1]),.9])
    s0=np.log(np.mean(x[:int(.8*N)]))
    starts=[[s0,1.,2.3,np.log(np.quantile(x,q)),pi] for q,pi in [(.75,.2),(.5,.4)]]
    for a,(q,pi) in itertools.product((1.5,3.,5.5),((.15,.7),(.8,.15),(.95,.04))):
        starts.append([np.log(x[:int(N*q)].mean()),1.,a,np.log(np.quantile(x,q)),pi])
    if not extra: starts=starts[:2]
    def model(p):
        ls,q,a,lt,f=p
        mc,md=mp.mp_values(x,q,np.exp(ls))
        tc,td=mp.tail_values(x,'sharp',a,np.exp(lt),1.)
        c=np.clip((1-f)*mc+f*tc,0,1)
        return c,md,td
    def residual(p,method):
        c,_,_=model(p)
        if method=='AD_only':
            return ad_residual(c,u)
        logS=np.log(np.maximum(1-c,1e-10))
        base=[4*(c-u) if method=='slope' else ad_residual(c,u),np.zeros(3)]
        for i,j in pairs:
            delta=np.maximum(logx[j]-logx[i],.12)
            base.append(.25*((logS[j]-logS[i])/delta-(logsu[j]-logsu[i])/delta))
        base.append(.15*(logS[upper]-logsu[upper]))
        return np.concatenate(base)
    def record(p,method,i,success,cost,evals):
        c,md,td=model(p)
        ls,q,a,lt,f=p
        t=np.exp(lt)*norm
        mix=(1-f)*md+f*td
        post=np.divide(f*td,mix,out=np.zeros_like(x),where=mix>0)
        k=int(np.cumprod(post[::-1]>=.5).sum())
        tail=[]
        for h in [13,26,39]:
            b=c[-h-1]
            tail.append(KS((c[-h:]-b)/(1-b)) if b<1-1e-12 else np.inf)
        return dict(matrix=name,method=method,start=i,converged=success,cost=cost,evals=evals,
                    alpha=a if f else '',onset=t if f else '',h=int((y>t).sum()) if f else '',
                    weight=f,contiguous_k=k,posterior_count=int((post>=.5).sum()),mu=np.exp(ls)*norm,
                    q=q,edge=np.exp(ls)*norm*(1+np.sqrt(q))**2,AD=AD(c),KS=KS(c),tailKS=np.mean(tail),
                    bound=bool(f and (a<=1.02001 or a>=6.49999)),weight_bound=bool(f and (f<.00011 or f>.89999)))
    attempts=[];winners=[]
    native=mp.fit_sharp_mp(y,(128,128))
    for method in ['slope','AD_slope','AD_only']:
        trials=[]
        for i,p in enumerate(starts):
            r=least_squares(residual,np.clip(p,lo+1e-9,hi-1e-9),bounds=(lo,hi),args=(method,),
                            loss='soft_l1',f_scale=.5,max_nfev=65,ftol=2e-5)
            row=record(r.x,method,i,r.success,r.cost,r.nfev)
            trials.append(row)
            attempts.append(row)
        w=min(trials[:2],key=lambda z:z['cost'])
        if method=='slope':
            assert np.allclose([w['alpha'],w['onset'],w['weight']],[native['alpha'],native['tail_onset'],native['tail_weight']],rtol=1e-6,atol=1e-10), (w,native)
        winners.append(w)
        good=[v for v in trials if v['converged']]
        winners.append(dict(min(good or trials,key=lambda z:z['cost']),method=method+'_multi'))
    opt=minimize_scalar(lambda ls:AD(mp.mp_values(x,1.,np.exp(ls))[0]),method='bounded',bounds=(lo[0],hi[0]),options={'xatol':1e-10})
    winners.append(record((opt.x,1.,2.3,0.,0.),'MP_only',0,opt.success,opt.fun,opt.nfev))
    return winners,attempts

if __name__=='__main__':
    spectra=json.loads(Path('../spectra.json').read_text())
    with ProcessPoolExecutor(6) as pool:
        runs=list(pool.map(run,spectra.items()))
    write('mp.csv',[w for wins,_ in runs for w in wins])
    write('starts.csv',[r for _,rows in runs for r in rows])
