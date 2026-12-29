"""CPU measurement on complete spectra. No clipping, trimming or target penalty."""
import numpy as np, pandas as pd, json,hashlib,sys,glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.WW_sharp_mp import mp_values, tail_values, fit_sharp_mp, sharp_mp_erg, frobenius_erg
from weightwatcher.WW_silverstein import fit_silverstein
B=999
def score(x,a,t):
    v=x[x>t]
    h=len(v)
    if h<2:return {}
    z=np.log(v/t)
    u=-np.expm1(-(a-1)*z)
    j=np.arange(h)/h
    ks=max((u-j).max(),(j+1/h-u).max())
    rmse=np.sqrt(np.mean(((1-a)*z-np.log(1-j-.5/h))**2))/np.log(10)
    return dict(ks=ks,rmse=rmse,h=h)
def boot(x,a,t,seed):
    # Conditional null given the lower order statistic. Apply PIT in batches.
    stat=score(x,a,t)
    if not stat:return {}
    h=stat['h']
    rng=np.random.default_rng(seed)
    j=np.arange(h)/h
    count=0
    for i in range(0,B,100):
        u=np.sort(rng.random((min(B-i,100),h)),axis=1)
        d=np.maximum((u-j).max(1),(j+1/h-u).max(1))
        count+=np.sum(d>=stat['ks'])
    return dict(stat,p=(1+count)/(B+1))
def analyze(row):
    x=np.array(row.pop('x'))
    m,n=row['m'],row['n']
    key=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
    threshold=x[-1-int(np.ceil(.1*m))]
    row.update(digest=key,common_cut=threshold)
    ans=[]
    curves={}
    for method in ['MLE','Slope-MP','Silverstein']:
        r=dict(row,method=method,status='ok')
        try:
            if method=='MLE':
                f=WWFit(x[x>0])
                a=f.alpha
                t=on=f.xmin
                k=len(f.data)
                r.update(native_D=f.D)
            elif method=='Slope-MP':
                f=fit_sharp_mp(x,(m,n))
                if not f['converged']:raise ValueError('no convergence')
                a,t,k=f['alpha'],f['tail_onset'],f['posterior_k']
                on=t
                p=f['tail_weight']
                cf=(1-p)*mp_values(x,f['q'],f['bulk_mean'])[0]+p*tail_values(x,'sharp',a,t,1.)[0]
                edge=f['bulk_mean']*(1+np.sqrt(f['q']))**2
                r.update(bulk_mean=f['bulk_mean'],edge=edge,weight=f['tail_weight'],q=f['q'],overlap=f['overlap'],
                         bound=f['alpha_at_bound'],native_D=f['tail_ks'])
            else:
                f=fit_silverstein(x,(m,n))
                assert f['init_source']=='sharp_mp'
                if not f['converged']:raise ValueError('no convergence')
                a,t,k=f['alpha'],f['empirical_cutoff'],f['k']
                on=f['population_onset']
                cf=np.interp(x,f['cdf_x'],f['cdf'],left=0.,right=1.)
                r.update(population_fraction=f['population_fraction'],attempted=f['n_starts'])
                r.update(starts=f['n_valid_starts'],spread=f['alpha_spread'],init=f['init_raw'],
                         bound=f['alpha_at_bound'],native_D=f['tail_ks'],cdf_ks=f['cdf_ks'])
            if method!='MLE':
                pos=np.arange(m)/m
                D=max(np.max(cf-pos),np.max(pos+1/m-cf))
                if method=='Silverstein':
                    np.testing.assert_allclose(D,f['cdf_ks'],atol=1e-9)
                r.update(full_ks=D,full_rmse=np.sqrt(np.mean((cf-pos-.5/m)**2)))
                curves[key+'_'+method]=cf
            e=sharp_mp_erg(x,a,on,k)
            r.update(alpha=a,cut=t,onset=on,k=k,erg=e['num_ERG_spikes'],gap=e['ERG_gap'],
                     old_gap=frobenius_erg(x,k)['ERG_gap_old'],abs_gap=abs(e['ERG_gap'])/m)
            r.update(boot(x,a,t,int(key[:8],16)))
            r.update({'common_'+k:v for k,v in score(x,a,threshold).items()})
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as err:
            r['status']=str(err)
        ans.append(r)
    return ans,curves
if __name__=='__main__':
    j,N=map(int,sys.argv[1:])
    inputs=[json.loads(l) for p in sorted(glob.glob('results/*.jsonl')) for l in open(p)]
    with ProcessPoolExecutor(3) as pool:
        batches=list(pool.map(analyze,inputs[j::N]))
    rows=[v for group,_ in batches for v in group]
    np.savez_compressed(f'part-{j}.npz',**{k:v for _,curves in batches for k,v in curves.items()})
    df=pd.DataFrame(rows)
    print(df.groupby(['method','status']).size())
    df.to_csv(f'part-{j}.csv',index=False)
