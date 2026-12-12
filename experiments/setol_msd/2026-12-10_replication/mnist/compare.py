"""Frozen-checkpoint evaluations of the SETOL all-layer grid, with no post-SVD retraining."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json,hashlib,gzip,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.special import logsumexp
from scan import ww
from window import windows
import weightwatcher_msd as msd

BASE=Path(__file__).resolve().parent
GH=BASE.parent/'github';out=BASE/'results'
out.mkdir(exist_ok=True)
FILES={'train-images-idx3-ubyte.gz':'f68b3c2dcbeaaa9fbdd348bbdeb94873','train-labels-idx1-ubyte.gz':'d53e105ee54ea40749a09fcbcd1e9432',
       't10k-images-idx3-ubyte.gz':'9fb629c4189551a2d022fa330f9573f3','t10k-labels-idx1-ubyte.gz':'ec29112dd5afa0611ce80d1b7f02629c'}

def dataset():
    global X,Y
    a=[]
    for name,digest in FILES.items():
        src=(GH/'setol-mnist-idx'/name).read_bytes()
        assert hashlib.md5(src).hexdigest()==digest
        a.append(np.frombuffer(gzip.decompress(src),np.uint8,offset=16 if 'images' in name else 8))
    X=np.concatenate([a[0],a[2]]).reshape(-1,784).astype(np.float32)/255
    Y=np.concatenate([a[1],a[3]])

def scan_fixed(x,a):
    if not np.isfinite(a) or a<=1:raise ValueError('Invalid filter exponent')
    best=np.inf;which=0
    rank=np.arange(1,len(x)+1)
    for k in range((x>1.e-5).sum(),1,-1):
        D=np.max(np.abs((x[:k]/x[k-1])**(1-a)-rank[:k]/k))
        if D<best:best=D;which=k
    return int(which),float(best)

def measures(s,n):
    x=s*s;m=len(s);w=ww(x[None,:]);a,_=msd.analyze_esd(x,n,m)
    alpha=a['msd_alpha4']
    fixed,ks=scan_fixed(x,alpha)
    h=np.log(x/x.mean());k=int(np.flatnonzero(h.cumsum()<0)[0]+1)
    try:
        k5=windows(a['msd_alpha_curve'],a['msd_fraction'],m/n,m)[1]
    except (AssertionError,ArithmeticError,ValueError):k5=-1
    d=dict(M=m,N=n,a4=alpha,curve=a['msd_alpha_curve'],scale=a['msd_scale'],fit_loss=a['msd_loss'],
          fraction=a['msd_fraction'],trace2=a['msd_trace_2'],alpha_ww=w['ww'][0],alpha_clip=w['clip'][0],
          k_erg=k,k_ww=int(w['k_ww'][0]),k_clip=int(w['k_clip'][0]),k_fixed=fixed,ks_fixed=ks,k5=k5,
          near_ww=abs(w['ww'][0]-2)<=.1,near=abs(alpha-2)<=.1,both=abs(alpha-2)<=.1 and abs(a['msd_alpha_curve']-2)<=.1)
    for name,t in [('ww',d['k_ww']),('clip',d['k_clip']),('fixed',fixed),('5',k5),('erg',k)]:
        if t>0:
            d['gap_'+name]=k-t
            d['lambda_'+name]=x[t-1]
            d['offset_'+name]=h[:t].mean()
            d['energy_'+name]=x[:t].sum()/x.sum()
            d['lambda_gap_'+name]=(x[t-1]-x[k-1])/x.mean()
    return d

def cut(decomp,r):
    u,s,v=decomp
    if r==len(s):return (u*s)@v
    sl=slice(None,r) if r>=0 else slice(-r,None)
    return (u[:,sl]*s[sl])@v[sl]

def analyze(item):
    a=Path(item)
    save=out/(a.parent.name+'_'+a.name)
    save.mkdir(exist_ok=True)
    arr=np.load(a/'final.npz')
    rec=json.loads((a/'history.jsonl').read_text().splitlines()[-1])
    keys=dict(seed=int(arr['seed']),lr=float(arr['lr']),epoch=int(arr['epoch']))
    assert rec['epoch']==keys['epoch'] and rec['patience']==3
    val=arr['val']
    ix={'train':np.setdiff1d(np.arange(60000),val),'validation':val,'test':np.arange(60000,70000)}
    np.testing.assert_array_equal(val,np.random.RandomState(keys['seed']).permutation(60000)[:6000])
    W=[arr[f'{i}.weight'] for i in [0,2,4]]
    b=[arr[f'{i}.bias'] for i in [0,2,4]]
    dec=[np.linalg.svd(w.astype(float),full_matrices=False) for w in W[:2]]
    esd={};rows=[]
    for j,(u,s,v) in enumerate(dec):
        role=f'FC{j+1}'
        esd[role]=s*s
        rows.append(dict(**keys,layer=role,**measures(s,v.shape[1])))
    pd.DataFrame(rows).to_csv(save/'spectra.csv',index=False)
    np.savez(save/'eigenvalues.npz',**esd)
    cases={'full':(300,100)}
    for label,col in [('WW','k_ww'),('clip','k_clip'),('ERG','k_erg'),('fixed','k_fixed'),('MSD5','k5')]:
        k,l=(int(r[col]) for r in rows)
        if min(k,l)<0:continue
        cases[label]=(k,l)
        if label!='clip':
            cases[label+'_FC1']=(k,100)
            cases[label+'_FC2']=(300,l)
        if label=='WW':cases['belowWW']=(-k,-l)
    # Evaluate full and SVD-truncated weights on the same examples, no rescaling.
    pre={};results=[];pred={};pred_cache={}
    ww2={}
    ref=None
    for key,(k,l) in cases.items():
        if (k,l) not in pred_cache:
            if k not in pre:
                w=W[0] if k==300 else cut(dec[0],k).astype(np.float32)
                pre[k]=np.maximum(0,X@w.T+b[0])
            if l not in ww2:ww2[l]=W[1] if l==100 else cut(dec[1],l).astype(np.float32)
            logits=np.maximum(0,pre[k]@ww2[l].T+b[1])@W[2].T+b[2]
            loss=logsumexp(logits.astype(float),axis=1)-logits[np.arange(len(X)),Y]
            guess=logits.argmax(axis=1).astype(np.uint8)
            if ref is None:
                ref=guess.copy();rl=loss.copy();rlog=logits.copy()
                assert int((ref[ix['test']]==Y[ix['test']]).sum())==rec['test_correct']
                assert int((ref[val]==Y[val]).sum())==rec['val_correct']
                assert abs(loss[ix['test']].mean()-rec['test_ce'])<2e-6
            pred_cache[k,l]=(guess,loss,np.abs(logits-rlog).max(axis=1))
        guess,loss,delta=pred_cache[k,l]
        pred[key]=guess
        for split,idx in ix.items():
            x=guess[idx];y=Y[idx];z=ref[idx]
            p=x==y;ok=z==y
            lost=(ok & ~p).sum();gained=(p & ~ok).sum()
            diff=(x!=z).sum();d=(int(p.sum())-int(ok.sum()))
            results.append(dict(**keys,case=key,split=split,r1=k,r2=l,n=len(y),correct=p.sum(),baseline_correct=ok.sum(),difference=d,
                accuracy=p.mean(),delta_pp=100*d/len(y),lost=lost,gained=gained,changed=diff,agreement=1-diff/len(y),exact_labels=diff==0,
                exact_accuracy=d==0,ce=loss[idx].mean(),delta_ce=(loss[idx]-rl[idx]).mean(),max_logit_change=delta[idx].max()))
    np.savez_compressed(save/'predictions.npz',truth=Y,validation=val,**pred)
    pd.DataFrame(results).to_csv(save/'metrics.csv',index=False)
    print(a.parent.name,a.name,[(round(r['alpha_ww'],3),round(r['a4'],3),r['k_ww'],r['k_erg'],r['k_fixed'],r['k5']) for r in rows],
           [(r['case'],r['difference'],r['changed']) for r in results if r['split']=='test' and r['case'] in ('WW','ERG','fixed','MSD5')],flush=True)

def collect():
    for label in ['spectra','metrics']:
        frame=pd.concat([pd.read_csv(p) for p in sorted(out.glob('LR_*/'+label+'.csv'))],ignore_index=True)
        frame=frame.sort_values(['lr','seed'])
        frame.to_csv(out/(label+'.csv'),index=False)

if __name__=='__main__':
    if 'collect' not in sys.argv:
        dataset()
        import multiprocessing
        paths=sorted(str(p.parent) for p in GH.glob('setol-LR-*/LR_*/seed_*/final.npz') if not (out/(p.parent.parent.name+'_'+p.parent.name)/'metrics.csv').exists() or '--force' in sys.argv)
        with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork')) as pool:list(pool.map(analyze,paths))
    collect()

