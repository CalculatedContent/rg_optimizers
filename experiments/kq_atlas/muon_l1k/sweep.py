"""Controls for optimizer termination, search bounds and initialization."""
from diagnose import *
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
def trial(rec):
    label,mix,idx,ftol,diff,cap,points=rec
    a,p,u,h=mix
    center=tuple(float(v) for v in mix)
    starts=list(ss._local_starts(center,(1.08,.001,x[0]*.1,1.),(6.5,.999,x[-1]*2,20.),False))
    start=starts[idx]
    out=dict(label=label,start=idx+1,ftol=ftol,diff=diff,cap=cap,knots=points,
        seed_alpha=a,seed_fraction=p,seed_scale=u)
    def wrap(*args,**kwargs):
        kwargs.update(ftol=ftol,diff_step=diff)
        kwargs['bounds'][1][0]=cap
        opt=ls(*args,**kwargs)
        out.update(stop=opt.status,nfev=opt.nfev,optimality=opt.optimality)
        return opt
    native=ss._forward
    def forward(*args,**kwargs):
        if 'bulk_points' not in kwargs:kwargs.update(bulk_points=points)
        return native(*args,**kwargs)
    ss.least_squares=wrap
    if points:ss._forward=forward
    try:
        f=method(x,128,0,None,start,'cdf')
        out.update({k:v for k,v in f.items() if not isinstance(v,np.ndarray) and k!='alpha_at_bound'})
        out.update(ks13=ss._tail_score(x[-14:],1.,f),cap_hit=f['alpha']>=cap-1e-5)
    finally:
        ss.least_squares=ls
        ss._forward=native
    return out
def jobs(task):
    if task=='sweep':
        for t in np.linspace(0,1,41):
            seed=seeds['A'] if t==0 else seeds['B'] if t==1 else np.array(seeds['A'])+t*(np.array(seeds['B'])-seeds['A'])
            yield (f't={t:.3f}',seed,2,5e-4,.003,6.5,0)
        for code in product('AB',repeat=3):
            seed=tuple(seeds[v][i] for i,v in enumerate(code))+(1.,)
            yield (''.join(code),seed,2,5e-4,.003,6.5,0)
    else:
        for tol,step,cap,knots in [(5e-4,.003,6.5,0),(1e-8,.003,6.5,0),(5e-4,.001,6.5,0),(5e-4,.003,10.,0),(5e-4,.003,20.,0),(5e-4,.003,6.5,1024)]:
            for idx in range(8) if tol==1e-8 else [2]:
                yield (task,seeds[task],idx,tol,step,cap,knots)
if __name__=='__main__':
    name=sys.argv[1]
    with ProcessPoolExecutor(int(os.getenv('WORKERS','2'))) as pool:
        df=pd.DataFrame(pool.map(trial,jobs(name)))
    df.to_csv(OUT/('sweep_'+name+'.csv'),index=False)
    print(df[['label','start','ftol','diff','cap','knots','alpha','population_fraction','cost','ks13','nfev']].round(6).to_string(index=False))
