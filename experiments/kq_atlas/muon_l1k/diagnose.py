"""Record the actual WW 0.9.3 optimization paths without changing residuals or selection."""
from pathlib import Path
import os,json,sys,hashlib
import numpy as np
from ww import WW_silverstein as ss
from ww.WW_sharp_mp import fit_sharp_mp
from threadpoolctl import threadpool_info
ROOT=Path('../results') if Path('../results/Muon-control.jsonl').exists() else Path('results')
OUT=Path('out')
OUT.mkdir(exist_ok=True)
d=next(i for i in map(json.loads,open(ROOT/'Muon-control.jsonl')) if (i['stage'],i['block'],i['role'])==('final',1,'K'))
x=np.array(d['x'])
assert d['step']==547250 and d['seed']=='1340'
sha=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
assert sha=='c5ed3eed0e3ed96b2bde28f273c30ff5ed47bee518fe86928908ec8472ac5ee3'
seeds={'A':(1.1527651866191844,0.024776669994537922,7.7059807429620095,1.),
       'B':(1.1528094023954047,0.024779353296268763,7.705984767622773,1.)}
method=ss._fit_one
ls=ss.least_squares
def serial(v):return v.tolist() if isinstance(v,np.ndarray) else v.item()
def track_ls(*args,**kwargs):
    trail=[]
    def callback(intermediate_result):
        v=intermediate_result
        trail.append([*v.x,float(v.cost),int(v.nfev)])
    calls=[]
    def watch(q):
        f=args[0](q)
        calls.append([*q,np.sum(np.sqrt(1+f*f)-1)])
        return f
    opt=ls(watch,*args[1:],callback=callback,**kwargs)
    trace[-1].update(calls=calls)
    trace[-1].update(path=trail,nfev=opt.nfev,optimality=opt.optimality,stop=opt.status)
    return opt
def track_one(*args,**kwargs):
    trace.append(dict(start=args[4]))
    row=method(*args,**kwargs)
    trace[-1]['fit']=row
    return row
def run(env,which):
    global trace
    trace=[]
    mp=fit_sharp_mp(x,(128,128))
    init=None if which==env else dict(zip(ss._SEED_KEYS,seeds[which]))
    ss._fit_one=track_one
    ss.least_squares=track_ls
    try:
        best=ss.fit_silverstein(x,(128,128),init=init)
    finally:
        ss._fit_one=method
        ss.least_squares=ls
    winner=next(i for i,row in enumerate(trace) if row['fit'] is best)
    rec=dict(env=env,seed=which,digest=sha,mp=mp,winner=winner,starts=trace,
             blas=threadpool_info(),avx512=np._core._multiarray_umath.__cpu_features__['AVX512F'])
    print(env,which,'winner',winner,best['alpha'],best['tail_ks'],flush=True)
    for i,t in enumerate(trace):
        r=t['fit']
        print(i,*[round(r[k],8) for k in ('alpha','population_fraction','population_scale','population_onset_ratio','cost','cdf_ks','tail_ks')],r['k'],t['nfev'],t['stop'])
    (OUT/(env+which+'.json')).write_text(json.dumps(rec,default=serial))
if __name__=='__main__':
    run(*sys.argv[1:])
