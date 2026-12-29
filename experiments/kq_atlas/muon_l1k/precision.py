"""Isolate log-onset derivative and forward accuracy effects at start 3.
The precision control modifies only an in-memory copy of WW's forward map.
"""
import inspect
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from diagnose import *
native=ss._forward
def forward(bits):
    if bits==34:
        return native
    src=inspect.getsource(native)
    assert src.count('range(34)')==1
    env=dict(vars(ss))
    exec(src.replace('range(34)', 'range(%d)'%bits),env)
    return env['_forward']

def trial(job):
    env,bits,floor,t=job
    seed=seeds['A'] if t==0 else seeds['B'] if t==1 else np.array(seeds['A'])+t*(np.array(seeds['B'])-seeds['A'])
    start=(seed[0]+.5,*seed[1:])
    ss._forward=forward(bits)
    out=dict(setting=env,t=t,bisections=bits,step_floor=floor)
    def monitor(r,p0,**kw):
        bnd=kw['bounds']
        def jac(p):
            # Copy the 2-point difference convention on these runs. Use the
            # actual representable step. Only the last column gets a floor.
            from scipy.optimize._numdiff import approx_derivative
            rel=np.full(len(p),.003)
            if p[-1]!=0:rel[-1]=max(.003,floor/abs(p[-1]))
            return approx_derivative(r,p,method='2-point',bounds=bnd,rel_step=rel)
        if floor:
            kw.update(jac=jac)
        if t==0 or t==1:
            def diff(h):
                pp=p0.copy()
                pp[-1]+=h
                return (r(pp)-r(p0))/(pp[-1]-p0[-1])
            ref=diff(3e-6)
            for j,h in enumerate([3e-9,3e-8,3e-7,3e-6,3e-5,3e-4]):
                out['deriv_'+str(j)]=np.linalg.norm(diff(h)-ref)/np.linalg.norm(ref)
        opt=ls(r,p0,**kw)
        out.update(nfev=opt.nfev,stop=opt.status)
        return opt
    ss.least_squares=monitor
    try:
        f=method(x,128,0,None,start,'cdf')
        out.update(alpha=f['alpha'],k=f['k'],cost=f['cost'],fraction=f['population_fraction'])
    finally:
        ss.least_squares=ls
        ss._forward=native
    out.update(ks13=ss._tail_score(x[-14:],1.,f))
    print(env,bits,floor,t,f['alpha'],f['cost'],flush=True)
    return out
if __name__=='__main__':
    label=sys.argv[1]
    jobs=[(label,b,h,t) for b,h in [(34,0),(34,3e-6),(52,0),(52,3e-6)] for t in np.linspace(0,1,11)]
    with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
        pd.DataFrame(pool.map(trial,jobs)).to_csv(OUT/('precision_'+label+'.csv'),index=False)
