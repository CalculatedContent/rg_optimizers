"""Apply joint 30%, 40%, 50% and combined windows to the same fixed Slope-MP bulk."""
from report_windows import *
sys.path.insert(0,str(HERE.parent/'tail'))
from cases import cases,mp
NAMES=RULES[:5]
@lru_cache(None)
def kernel():
    lib=ct.CDLL(str(HERE/'slope.so'))
    lib.mix.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
    lib.mix.restype=None
    return lib
def profile(y,s):
    n=len(y)
    b=mp.mp_values(y,s['q'],s['mu'])[0]
    fr=np.array([1/128,1/64,1/32,1/16,1/8,1/4,3/8,1/2,5/8,3/4,7/8])
    ts=np.unique(np.r_[np.quantile(y,1-fr),np.clip(s['xmin']*np.array([.8,1.,1.25]),.1*y[0],y[-1])])
    al=np.unique(np.r_[panel.A,s['alpha']])
    fs=np.unique(np.r_[fr,.9,s['pi']])
    a=np.repeat(al,len(ts))
    t=np.tile(ts,len(al))
    out=np.zeros((len(a),len(fs),len(NAMES)))
    lx=np.log(y);lt=np.log(t);h=sizes(n,0)
    kernel().mix(n,len(a),len(fs),lx.ctypes.data,b.ctypes.data,a.ctypes.data,lt.ctypes.data,
                 fs.ctypes.data,h.ctypes.data,out.ctypes.data)
    pars=np.array([np.repeat(a,len(fs)),np.repeat(t,len(fs)),np.tile(fs,len(a))]).T
    out[out>1e45]=np.inf
    return pars,out.reshape(-1,len(NAMES))
def score_case(task):
    job,s=task
    label,x,shape,pair,truth=job
    y=x[x>1e-12*np.max(x)]
    n=len(y)
    if n<12:
        return [dict(label=label,rule=rule,status='small',n=len(x),suite='real') for rule in NAMES]
    pars,loss=profile(y,s)
    lo=pars.min(axis=0);hi=pars.max(axis=0)
    output=[]
    for j,rule in enumerate(NAMES):
        i=loss[:,j].argmin()
        a,t,f=pars[i]
        def components(v):
            b,db=mp.mp_values(v,s['q'],s['mu'])
            g,dg=mp.tail_values(v,'sharp',a,t,1.)
            density=(1-f)*db+f*dg
            k=int(np.cumprod(np.divide(f*dg,density,out=np.zeros_like(dg),where=density>0)[::-1]>=.5).sum())
            return (1-f)*b+f*g,k
        p,k=components(y)
        q,h=check(p,k,rule)
        assert np.isfinite(q) and np.isclose(q,loss[i,j],atol=2e-8,rtol=1.e-5),(label,rule,q,loss[i,j])
        r=dict(label=label,n=len(x),usable=n,rule=rule,status='ok',rank=k,alpha=a,onset=t,pi=f,
               h=h,loss=q,edge=int(np.any((pars[i]==lo)|(pars[i]==hi))),
               full_KS=ks(p),full_AD=ad(p),bulk_converged=s['bulk_converged'],suite='real')
        if pair is not None:
            v,_=components(pair)
            suite,kind,_=label.split(':')
            ta,tk,to=truth
            r.update(suite=suite,kind=kind,true_k=tk,true_alpha=ta if ta>1 else None,
                     true_onset=to if ta>1 else None,test_KS=ks(v),test_AD=ad(v))
        output.append(r)
    return output
def main(workers):
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd',
                    '-fPIC','-shared',str(HERE/'slope.cpp'),'-o',str(HERE/'slope.so')],check=True)
    origin=HERE.parent/'tail'/'out'
    native=pd.read_csv(origin/'Slope_native.csv.gz').set_index('label').to_dict('index')
    with ProcessPoolExecutor(workers) as pool:
        tasks=((case,native[case[0]]) for case in cases())
        t=time.time();rows=[]
        for i,chunk in enumerate(pool.map(score_case,tasks,chunksize=4),1):
            rows.extend(chunk)
            if i%200==0:print(i,time.time()-t,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==1992*5 and not df.duplicated(['label','rule']).any()
    old=pd.read_csv(origin/'Slope_AD.csv.gz').query("status=='ok'").set_index('label')
    new=df.query("status=='ok' and rule=='AD'").set_index('label')
    assert set(old.index)==set(new.index)
    delta=(new.loss-old.loss).abs()
    print('AD profile replay',len(delta),delta.max(),(delta>1e-6).sum(),flush=True)
    assert (delta<1e-5).all()
    for key in ['native','dyadic','drop2']:
        f=pd.read_csv(origin/f'Slope_{key}.csv.gz').rename(columns={'xmin':'onset','KS':'full_KS','AD':'full_AD'})
        f['rule']=key
        f['edge']=f[['alpha_edge','weight_edge','onset_edge']].max(axis=1)
        df=pd.concat([df,f[df.columns.intersection(f.columns)]],ignore_index=True)
    real=df[df.suite=='real'].copy()
    sim=df[df.suite!='real'].copy()
    for key in NAMES:
        write('Slope_'+key+'.csv.gz',real[real.rule==key].dropna(axis=1,how='all'))
    write('slope_controls.csv.gz',sim)
    meta=pd.read_csv(HERE.parent/'out'/'matrices_AD.csv')
    real=real.merge(meta[['label','family','role']],on='label',validate='many_to_one')
    summarize(sim,real,'slope')
if __name__=='__main__':main(int(sys.argv[1]))
