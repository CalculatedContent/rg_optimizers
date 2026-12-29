"""Cross-method rank scan. Run from grid/ with PYTHONPATH=.:<WW parent>."""
import argparse, ctypes as ct, functools, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from cases import HERE,OUT,cases,baseline,mp,common
from search import ks,ad
from report import calc
from panel import A
RULES=common.RULES
EXTRA=['ADraw','fixed']
def compile_cpp():
    subprocess.run(['g++','-std=c++17','-O3','-ffast-math','-march=native','-ffp-contract=off','-fopenmp-simd',
                    '-shared','-fPIC',str(HERE/'rank.cpp'),'-o',str(HERE/'rank.so')],check=True)
@functools.lru_cache(None)
def kernel():
    dll=ct.CDLL(str(HERE/'rank.so'))
    dll.mle.restype=dll.mix.restype=None
    dll.mle.argtypes=[ct.c_int]+[ct.c_void_p]*4
    dll.mix.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    return dll
@functools.lru_cache(None)
def sizes(n):
    return np.array([common.windows(i) for i in range(n-1,9,-1)],dtype=np.int32)
def grid_mle(y,alphas):
    n=len(y)
    assert n>10 and np.all(alphas[:n-10]>1.)
    lx=np.log(y); a=np.ascontiguousarray(alphas,dtype=float)
    out=np.zeros((n-10,8))
    kernel().mle(n,lx.ctypes.data,a.ctypes.data,sizes(n).ctypes.data,out.ctypes.data)
    out[out>1e45]=np.inf
    return out
def grid_mp(y,s):
    n=len(y)
    b=mp.mp_values(y,s['q'],s['bulk_mean'])[0]
    # Include each native parameter exactly. Add a geometric rank grid and adjacent
    # multipliers to let the mass and onset vary independently at fixed bulk.
    fr=np.array([1/128,1/64,1/32,1/16,1/8,1/4,3/8,1/2,5/8,3/4,7/8])
    u=s['tail_onset']
    ts=np.unique(np.r_[np.quantile(y,1-fr),np.clip(u*np.array([.8,1.,1.25]),.1*y[0],y[-1])])
    al=np.unique(np.r_[A,s['alpha']])
    fs=np.unique(np.r_[np.clip(fr,.0001,.90),.9,s['tail_weight']])
    a=np.repeat(al,len(ts))
    t=np.tile(ts,len(al))
    out=np.zeros((len(a),len(fs),len(RULES)))
    lx=np.log(y); lt=np.log(t); h=common.windows(n)
    kernel().mix(n,len(a),len(fs),lx.ctypes.data,b.ctypes.data,a.ctypes.data,lt.ctypes.data,
                 fs.ctypes.data,h.ctypes.data,out.ctypes.data)
    candidates=np.array([np.repeat(a,len(fs)),np.repeat(t,len(fs)),np.tile(fs,len(a))]).T
    out[out>1e45]=np.inf
    return candidates,out.reshape(-1,len(RULES))
def diag(p):
    if not len(p):return {}
    out={'KS':ks(p),'AD':ad(p)}
    if len(p)>=10:
        scores=calc(p)[0]
        out.update(zip(RULES,scores))
        out['ADraw']=scores[1]*len(p)
        out['fixed']=scores[1]+np.mean([ad((p[-r:]-p[-r-1])/(1-p[-r-1]))
                                   if 1-p[-r-1]>1e-12 else np.inf for r in (2,4,8)])
    return out
def fit_case(task):
    job,base=task
    label,x,shape,held,truth=job
    tag,native,s,alphas,ds=baseline(job) if base is None else base
    assert label==tag
    y=x[x>1e-12*np.max(x)]; n=len(y)
    info=dict(label=label,n=len(x),usable=n,suite='real',kind='real')
    if truth:
        info.update(suite=label.split(':')[0],kind=label.split(':')[1],true_k=truth[1])
        if truth[0]>1:info.update(true_alpha=truth[0],true_onset=truth[2])
    rows=[]
    def record(method,alpha,xmin,rank,loss,**kw):
        row=dict(**info,method=method,alpha=alpha,xmin=xmin,rank=rank,loss=loss,status='ok',**kw)
        h=int((y>xmin).sum());row['h']=h
        ismp=method.startswith('Slope')
        def model(v):
            c=mp.tail_values(v,'sharp',alpha,xmin,1.)[0]
            if ismp:
                b=mp.mp_values(v,s['q'],s['bulk_mean'])[0]
                return (1.-row['pi'])*b+row['pi']*c
            return c[v>xmin]
        p=model(y)
        sc=diag(p)
        rule=method.split('_')[1]
        if rule!='native':
            assert np.isclose(sc[rule],loss,atol=5e-8,rtol=2e-5),(label,method,sc[rule],loss)
        row.update({k:sc.get(k) for k in RULES})
        row['rank_frac']=rank/len(x)
        row['low_rank']=int(rank<=10)
        # Top-10 conditional KS is only defined where the model covers the threshold.
        def top(v):
            p=model(v)
            if len(v)<11 or (not ismp and v[-11]<xmin):return np.nan
            if not ismp:
                return ks(-np.expm1((1-alpha)*np.log(v[-10:]/v[-11])))
            if 1-p[-11]<=1e-12:return np.nan
            return ks((p[-10:]-p[-11])/(1-p[-11]))
        row['top10_KS']=top(y)
        if held is not None:
            test=model(held)
            row.update(test_n=len(test),test_KS=ks(test) if len(test) else None,
                       test_AD=ad(test) if len(test) else None,test_top10_KS=top(held))
        rows.append(row)
    def mle_record(rule,i,loss,**kw):
        record('MLE_'+rule,alphas[i],y[i],n-i,loss,native_KS=ds[i],
               rank_edge=int((i==0) or (n-i<=11)),**kw)
    ix=int(np.searchsorted(y,native['xmin']))
    assert native['xmin']==y[ix] and native['alpha']==alphas[ix]
    mle_record('native',ix,native['D'],candidates=n-1 if n>=20 else n-7,ww_data_len=native['rank'])
    def missing(method,status):
        rows.append(dict(**info,method=method,status=status,candidates=0))
    if n>10:
        ml=grid_mle(y,alphas)
        for d,rule in enumerate(RULES+EXTRA):
            i=ml[:,d].argmin()
            if np.isfinite(ml[i,d]):
                mle_record(rule,i,ml[i,d],candidates=np.isfinite(ml[:,d]).sum())
            else:missing('MLE_'+rule,'unsupported')
    else:
        for rule in RULES+EXTRA:missing('MLE_'+rule,'h_below_10')
    if s is None:
        for rule in ['native']+RULES:missing('Slope_'+rule,'usable_below_12')
    else:
        mc,md=mp.mp_values(y,s['q'],s['bulk_mean'])
        def slope_record(rule,a,t,f,loss,num,t_edge=0,f_edge=0,a_edge=None):
            td=mp.tail_values(y,'sharp',a,t,1.)[1]
            mix=(1-f)*md+f*td
            sel=np.divide(f*td,mix,out=np.zeros_like(y),where=mix>0)>=.5
            k=int(np.cumprod(sel[::-1]).sum())
            if rule=='native':
                assert (k,sel.sum())==(s['k'],s['posterior_k']), (label,s,k,sel.sum())
            record('Slope_'+rule,a,t,k,loss,q=s['q'],mu=s['bulk_mean'],pi=f,posterior=int(sel.sum()),
                   bulk_converged=int(s['converged']),alpha_bound=int(a<=1.02001 or a>=6.49999),
                   alpha_edge=a_edge,weight_edge=f_edge,onset_edge=t_edge,candidates=num)
        slope_record('native',s['alpha'],s['tail_onset'],s['tail_weight'],s['score'],2,
                     int(s['tail_onset']<=.10001*y[0] or s['tail_onset']>=.99999*y[-1]),
                     int(s['tail_weight']<=.00011 or s['tail_weight']>=.89999),int(s['alpha_at_bound']))
        pars,L=grid_mp(y,s)
        lo,hi=pars.min(axis=0),pars.max(axis=0)
        for d,rule in enumerate(RULES):
            i=L[:,d].argmin()
            if np.isfinite(L[i,d]):
                a_edge,t_edge,f_edge=map(int,(pars[i]==lo)|(pars[i]==hi))
                slope_record(rule,*pars[i],L[i,d],np.isfinite(L[:,d]).sum(),t_edge,f_edge,a_edge)
            else:missing('Slope_'+rule,'unsupported')
    return rows
def main(workers):
    compile_cpp()
    start=time.time()
    rows=[]
    jobs=((j,None) for j in cases())
    with ProcessPoolExecutor(workers) as pool:
        for i,new in enumerate(pool.map(fit_case,jobs,chunksize=2),1):
            rows.extend(new)
            if i%100==0:print(i,round(time.time()-start,1),flush=True)
    write(rows)
def write(rows):
    df=pd.DataFrame(rows)
    assert len(df)==1992*16 and not df.duplicated(['label','method']).any()
    for key,g in df.groupby('method'):
        g.dropna(axis=1,how='all').to_csv(OUT/(key+'.csv.gz'),index=False,
               float_format='%.12g',compression={'method':'gzip','mtime':0})
    print(df.groupby(['method','status']).size())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('workers',nargs='?',type=int,default=2)
    main(p.parse_args().workers)
