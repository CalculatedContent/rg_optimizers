"""Fixed comparison for SGDM Shakespeare seeds 1340 through 1344, step 20,000."""
from pathlib import Path
import sys, os, time, json, hashlib
HERE=Path(__file__).resolve().parent
SINGLE=HERE.parent/'shakespeare'
sys.path.insert(0,str(SINGLE))
from model import *
from ranks import layers,windows,ww,analyze_esd
import test_shakespeare as test
import multiprocessing as mp

def fixed_ks(x,a):
    """Minimize the specified KS criterion over all k = 2,...,count(x > 1e-5). Ties favor larger k."""
    if not np.isfinite(a) or a<=1:return np.nan,np.nan
    best=(np.inf,np.nan)
    idx=np.arange(1,len(x)+1)
    for k in range(int(np.sum(x>1e-5)),1,-1):
        err=np.max(abs(np.exp(-(a-1)*np.log(x[:k]/x[k-1]))-idx[:k]/k))
        if err<best[0]:best=(err,k)
    return best[1],best[0]

def read_seed(seed,source):
    src=source/f'seed_{seed}'
    if not src.exists() and seed==1340:src=HERE.parent/'github'/'sgdm-1340-spectral-inputs'
    checks=json.loads((src/'checks.json').read_text())
    if checks.get('seed',seed)!=seed:raise AssertionError('Check seed ID')
    path=src/'final.npz'
    model=load_model(path)
    if (src/'validation.npy').exists():assert np.array_equal(np.load(src/'validation.npy'),validation_data(None))
    return model,float(checks['final']['loss']),hashlib.sha256(path.read_bytes()).hexdigest()

def get_ranks(model,seed):
    sources=layers(model)
    rows=[];spectra=[];decompositions={}
    for name,(key,sl) in sources.items():
        W=model[key][sl].astype(float)
        decompositions[name]=np.linalg.svd(W,full_matrices=False)
        ev=decompositions[name][1]**2
        N,M=sorted(W.shape,reverse=True)
        h=np.log(ev/ev.mean())
        kerg=int(np.flatnonzero(h.cumsum()<0)[0]+1)
        p=ww(ev[None,:]);kw=int(p['k_clip'][0])
        status='ok';wstatus='ok'
        a=curve=f=C2=loss=k4=k5=k6=np.nan
        try:
            out,_=analyze_esd(ev,N,M)
            a,curve,f,C2,loss=(out[k] for k in ['msd_alpha4','msd_alpha_curve','msd_fraction','msd_trace_2','msd_loss'])
            if not np.isfinite(a):status='alpha4 unavailable'
            if out['msd_fit_status']=='boundary':status='parameter boundary'
        except (ArithmeticError,AssertionError,ValueError,RuntimeError) as e:status=str(e) or type(e).__name__
        if np.isfinite(curve) and np.isfinite(f) and 1.25<curve<5:
            try:
                k4,k5,k6=windows(curve,f,M/N,M)
                if k5==0:wstatus='empty window'
            except (ArithmeticError,AssertionError,ValueError,RuntimeError) as e:wstatus=str(e) or type(e).__name__
        else:wstatus='curve undefined or on boundary'
        kfix,dfix=fixed_ks(ev,a)
        def raw(k):return 1+1/(h[:k].mean()-h[k-1]) if k>1 else np.nan
        def mean(k):return h[:k].mean() if k>0 else np.nan
        near=bool(abs(a-2)<=.1)
        both=near and bool(abs(curve-2)<=.1)
        rows.append(dict(seed=seed,name=name,role=name[:-1],block=int(name[-1]),N=N,M=M,
           a4=a,curve=curve,near=near,both=both,qk=name[0] in 'QK',fraction=f,C2=C2,curve_loss=loss,fit_status=status,window_status=wstatus,alpha_ww=p['clip'][0],
           k_ww=kw,n_clipped=int(p['dropped'][0]),k_erg=kerg,k4=k4,k5=k5,k6=k6,k_fixed=kfix,ks_fixed=dfix,
           gap=kerg-kw,gap_k5=kerg-k5,gap_fixed=kerg-kfix,log_ww=mean(kw),log_erg=mean(kerg),log_k5=mean(k5),log_fixed=mean(kfix),
           alpha_raw_ww=raw(kw),alpha_raw_erg=raw(kerg),alpha_raw_k5=raw(k5),alpha_raw_fixed=raw(kfix)))
        spectra.append(pd.DataFrame(dict(seed=seed,name=name,k=np.arange(1,M+1),eigenvalue=ev,trace_log=h.cumsum(),log_mean=h.cumsum()/np.arange(1,M+1),trace_fraction=ev.cumsum()/ev.sum())))
    tab=pd.DataFrame(rows).set_index('name')
    if seed==1340:
        precedent=pd.read_csv(SINGLE/'ranks.csv').set_index('name')
        for k in ['a4','curve','k_ww','k_erg','k5']:np.testing.assert_allclose(tab[k],precedent[k],atol=1e-7)
    return tab,pd.concat(spectra),decompositions

def prep(seed,source):
    test.model,archive,sha=read_seed(seed,source)
    tab,esd,test.dec=get_ranks(test.model,seed)
    test.sources=layers(test.model)
    test.cache=[[] for _ in range(4)]; labels=[]
    for tokens,target in batch_triples(validation_data(None),32):
        x=test.model['wte'][tokens]+test.model['wpe'][:tokens.shape[1]]
        labels.append(target.ravel())
        for i in range(4):
            test.cache[i].append(x)
            if i<3:x=run_block(x,test.model,i)
    test.y=np.concatenate(labels)
    test.ref_loss,test.ref_hat,test.ref_logits=test.evaluate(test.model,0)
    test.ref_right=test.ref_hat==test.y
    delta=test.ref_loss.mean()-archive
    assert abs(delta)<1.e-6,(seed,archive,delta)
    assert len(test.y)==55769
    return tab,esd,dict(seed=seed,sha256=sha,ce_archive=archive,ce_recomputed=test.ref_loss.mean(),error=delta,targets=len(test.y),correct=test.ref_right.sum())

def make_cases(tab):
    groups={'near':tab[tab.near].index,'both':tab[tab.both].index,
          'nearQK':tab[tab.near & tab.qk].index,'bothQK':tab[tab.both & tab.qk].index,'pair2':['K2','Q2']}
    groups.update({k:[k] for k in tab[tab.near].index})
    cases=[('baseline','full',(), 'ok')]
    for name,keys in groups.items():
        for scheme,col in [('WW','k_ww'),('ERG','k_erg'),('MSD5','k5'),('fixed','k_fixed')]:
            if name not in ('near','both','nearQK','bothQK','pair2') and scheme not in ('WW','fixed'):continue
            if len(keys)==0:
                cases.append((name,scheme,(),'empty group'))
                continue
            if any(not np.isfinite(tab.loc[k,col]) or tab.loc[k,col]<1 for k in keys):
                cases.append((name,scheme,(),'unresolved cutoff'))
                continue
            kk=tuple(sorted((k,int(tab.loc[k,col])) for k in keys))
            cases.append((name,scheme,kk,'ok'))
    return cases

def worker(k):
    row,_,_,pred=test.intervention(k)
    return row,pred

def run(seed,args):
    start=time.monotonic()
    tab,spectra,check=prep(seed,args.source)
    dest=HERE/f'seed_{seed}'
    dest.mkdir(exist_ok=True)
    pd.DataFrame([check]).to_csv(dest/'check.csv',index=False)
    tab.to_csv(dest/'ranks.csv')
    spectra.to_csv(dest/'esd.csv.gz',index=False)
    print(f'{seed} full-model agreement {check["error"]:.2g}, near {tab[tab.near].index.tolist()}, both {tab[tab.both].index.tolist()}',flush=True)
    cases=make_cases(tab)
    jobs=list(dict.fromkeys(kk for g,s,kk,status in cases if status=='ok'))
    rows=[];pred={'truth':test.y}
    with mp.get_context('fork').Pool(args.workers) as pool:
        for key,(row,hat) in zip(jobs,pool.imap(worker,jobs)):
            for group,scheme,kk,status in cases:
                if kk!=key or status!='ok':continue
                label=group+'_'+scheme
                gap=[int(tab.loc[k,'k_erg'])-v for k,v in key]
                rows.append(dict(seed=seed,group=group,rule=scheme,case=label,status=status,
                   projections=len(key),names=' '.join(k for k,v in key),retained=' '.join(str(v) for k,v in key),total_kept=sum(v for k,v in key),
                   mean_abs_gap=np.mean(np.abs(gap)) if gap else np.nan,max_abs_gap=max(map(abs,gap)) if gap else np.nan,**row))
                pred[label]=hat
                print(seed,label,row['correct'],row['different_top1'],round(row['delta_ce'],7),round(row['delta_pp'],5),round(time.monotonic()-start,2),flush=True)
            pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    for g,s,kk,status in cases:
        if status!='ok':rows.append(dict(seed=seed,group=g,rule=s,case=g+'_'+s,status=status))
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    np.savez_compressed(dest/'predictions.npz',**pred)
    for row in rows:
        if row['status']=='ok':
            hat=pred[row['case']]
            assert np.sum(hat==test.y)==row['correct']
            assert np.sum(pred['baseline_full']!=hat)==row['different_top1']
    if seed==1340:
        old=pd.read_csv(SINGLE/'metrics.csv').set_index('case')
        for row in rows:
            label=row['case'].replace('near_','near8_')
            if label in old.index:
                assert old.loc[label,'correct']==row['correct']
                assert old.loc[label,'different_top1']==row['different_top1']
    print(seed,'verified',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(1340,1345)))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--source',type=Path,default=HERE.parent/'github'/'sgdm-five')
    args=p.parse_args()
    for seed in args.seeds:run(seed,args)
if __name__=='__main__':main()

