"""Reproduce Tiny Shakespeare attention score operators from two frozen CPU states."""
import argparse, hashlib, json, math, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import weightwatcher as ww
from weightwatcher.WW_sharp_mp import sharp_mp_erg, frobenius_erg
from read_pt import checkpoints

WW_SHA = "8a82ea0e8c9e46c3f347499b74e16080ef19e474"
STATES = {24000:"2edb4839db020c74db2155986c553e0d22753a0a5490406a809c9aa0fe5478f3",
          19500:"a7a9a68effe815ee0fd27865a60d056ff6d321240cf1ff37f81f42f6d30cdc58"}
DRAWS=999
SEED=240001340
WATCH=ww.WeightWatcher()

def state(path, step):
    with zipfile.ZipFile(path) as z:
        found=[ck for _,ck in checkpoints(z) if ck['progress']['best_step']==step]
    assert len(found)==1
    c=found[0]
    assert c['identity']['arm'] in ('adamw','native') and c['identity']['seed']==1340
    p=c['progress']
    s=p['best_state']
    assert np.array_equal(s['lm_head.weight'],s['transformer.wte.weight'])
    digest=hashlib.sha256(b''.join(w.tobytes() for k,w in sorted(s.items())
                             if w.ndim==2 and k.endswith('weight') and k!='lm_head.weight')).hexdigest()
    assert digest==STATES[step],(digest,step)
    assert len([k for k in s if k.endswith('attn.c_attn.weight')])==4
    assert not any(k.endswith('attn.c_attn.bias') for k in s)
    print(step,p['step'],math.exp(p['best_loss']),digest,flush=True)
    return s,math.exp(p['best_loss'])

def fit(x,shape):
    # Pass the actual full shape and all raw squared singular values, no top clipping.
    x=np.sort(x)
    out={'wwfit_eligible':int(np.count_nonzero(x>1e-5)),
         'slope_eligible':int(np.count_nonzero(x>x[-1]*1e-12))}
    details={}
    for code,pkg in [('mle','ww'),('slope','sharp_mp')]:
        opt={} if pkg=='ww' else dict(matrix_shape=shape,sharp_mp_details=details)
        a,_,lo,hi,D,sig,k,_,_,status,warn=WATCH.fit_powerlaw(x.copy(),plot=False,savefig=False,pl_package=pkg,**opt)
        valid=(status=='success' and np.isfinite(a) and a>1 and 0<k<=len(x) and lo>0 and np.isfinite(D))
        out[code+'_status']='success' if valid else 'failed'
        out[code+'_error']='' if valid else (details.get('sharp_mp_error') or warn or status)
        for key,v in [('alpha',a),('xmin',lo),('k',k),('ks',D),('sigma',sig)]:
            out[code+'_'+key]=v if valid else np.nan
        if valid and code=='slope':
            er=sharp_mp_erg(x,a,lo,k)
            out.update(ERG_gap_new=er['ERG_gap'],ERG_rank_new=er['num_ERG_spikes'],**frobenius_erg(x,k))
    out.update(details)
    return out

def spectrum(W,role,meta,rows,vals):
    sv=np.linalg.svd(W,compute_uv=False)
    x=sv**2
    rank=int(np.count_nonzero(sv>sv[0]*max(W.shape)*np.finfo(float).eps))
    forced=96 if role=='QTK' and meta['scope']=='head' else 0
    assert rank==len(sv)-forced,(meta,role,rank)
    if forced:
        assert np.max(x[32:])<x[0]*1e-24
    assert math.isclose(x.sum(),(W*W).sum(),rel_tol=1e-11)
    p=x/x.sum()
    r=dict(**meta,role=role,rows=W.shape[0],cols=W.shape[1],rank=rank,structural_zeros=forced,
           energy=x.sum(),lambda_max=x[0],top1_share=p[0],top5_share=p[:5].sum(),
           stable_rank=1/p[0],participation_ratio=1/(p@p),entropy_rank=np.exp(-p[p>0]@np.log(p[p>0])),
           rank90=int(np.searchsorted(np.cumsum(p),.90)+1),**fit(x,W.shape))
    rows.append(r)
    for i,(s,lam) in enumerate(zip(sv,x)):
        vals.append(dict(**meta,role=role,mode=i+1,singular_value=s,lambda_raw=lam,
                  energy_share=p[i],structural_zero=bool(i>=rank),
                  lambda_score=lam/32 if role=='QTK' else np.nan))
    return r,x

def rotations(rng):
    # Independent Haar O(32) basis changes in the key output space, one per head.
    q,r=np.linalg.qr(rng.normal(size=(4,32,32)))
    return q*np.sign(np.diagonal(r,axis1=-2,axis2=-1))[:,None,:]

def controls(q,k,observed,step,b,outputs,band):
    rng=np.random.default_rng([SEED,b])
    # Thin QR factors reduce each head null SVD to an exact 32 x 32 problem.
    aq=np.linalg.qr(q.transpose(0,2,1),mode='r')
    ak=np.linalg.qr(k.transpose(0,2,1),mode='r')
    ensemble=np.empty((DRAWS,5,128))
    ensemble.fill(0)
    for t in range(DRAWS):
        R=rotations(rng)
        core=aq@R@ak.transpose(0,2,1)
        y=np.linalg.svd(core,compute_uv=False)**2
        agg=q.reshape(128,128).T@(R@k).reshape(128,128)
        u=np.linalg.svd(agg,compute_uv=False)**2
        if t==0:
            np.testing.assert_allclose(R@R.transpose(0,2,1),np.tile(np.eye(32),(4,1,1)),atol=1e-12)
            np.testing.assert_allclose(np.linalg.svd(q.transpose(0,2,1)@R@k,compute_uv=False)[:,:32]**2,
                                       y,rtol=1.e-9,atol=1.e-13)
        ensemble[t,:4,:32]=y
        ensemble[t,4]=u
    for i,(r,x) in enumerate(observed):
        e=ensemble[:,i,:r['rank']]
        energy=e.sum(1)
        share=e[:,0]/energy
        # The null mean follows from E[R K K' R'] = trace(K K') I / d.
        analytic=((q*q).sum((1,2))*(k*k).sum((1,2)))/32
        exact=analytic[i] if i<4 else analytic.sum()
        r.update(null_mean_energy=exact,energy_ratio=r['energy']/exact,
                 null_energy_ratio_lo=np.quantile(energy/exact,.025),null_energy_ratio_hi=np.quantile(energy/exact,.975),
                 null_top1_median=np.median(share),null_top1_lo=np.quantile(share,.025),
                 null_top1_hi=np.quantile(share,.975),null_draws=DRAWS,
                 p_energy_high=(1+np.count_nonzero(energy>=r['energy']))/(1+DRAWS),
                 p_top1_high=(1+np.count_nonzero(share>=r['top1_share']))/(1+DRAWS))
        meta={key:r[key] for key in ['step','block','scope','head']}
        for idx,v in enumerate(np.quantile(e,[.025,.5,.975],axis=0).T):
            band.append(dict(**meta,mode=idx+1,lower=v[0],median=v[1],upper=v[2],observed=x[idx]))
        for t in range(DRAWS):
            outputs.append(dict(**meta,draw=t+1,energy=energy[t],top1_share=share[t]))

def main(args):
    assert ww.__version__=='0.9.3' and os.environ['WW_SHA']==WW_SHA
    df=pd.read_csv(args.selection)
    pool=df[(df.arm=='native')&(df.selection=='best_validation')].sort_values('validation_ppl')
    assert set(pool.seed)==set(range(1340,1345)) and len(pool)==5
    best=pool.iloc[0]
    assert (best.seed,best.step)==(1340,24000)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    pool[['seed','step','validation_ppl']].to_csv(out/'selection.csv',index=False)
    rows=[];vals=[];random_rows=[];bands=[];matrices={};checks=[];metrics={}
    X=np.random.default_rng(917).normal(size=(64,128))
    for step,path in [(24000,args.best),(19500,args.early)]:
        state_dict,ppl=state(path,step)
        metrics[step]=ppl
        for b in range(4):
            c=state_dict[f'transformer.h.{b}.attn.c_attn.weight'].astype(np.float64)
            assert c.shape==(384,128)
            Q,K,V=np.split(c,3,axis=0)
            q=Q.reshape(4,32,128);k=K.reshape(4,32,128)
            parts=q.transpose(0,2,1)@k
            whole=Q.T@K
            np.testing.assert_allclose(parts.sum(0),whole,rtol=1e-11,atol=1e-13)
            # Use the original packed forward pass, not a second multiplication of the product.
            act=(X@c.T).reshape(64,3,4,32)
            expected=np.einsum('thd,shd->hts',act[:,0],act[:,1])/np.sqrt(32)
            rebuilt=X@parts@X.T/np.sqrt(32)
            err=np.max(np.abs(expected-rebuilt))
            assert err<1e-10
            checks.append(dict(step=step,block=b,score_error=err,sum_error=np.max(np.abs(parts.sum(0)-whole))))
            comparisons=[]
            for h in range(5):
                scope='head' if h<4 else 'block_sum'
                meta=dict(step=step,block=b,scope=scope,head=h if h<4 else None)
                A,B,M=(q[h],k[h],parts[h]) if h<4 else (Q,K,whole)
                matrices[f's{step}_b{b}_'+('h'+str(h) if h<4 else 'sum')]=M
                for role,W in [('Q',A),('K',B),('QTK',M)]:
                    r,x=spectrum(W,role,meta,rows,vals)
                    if role=='QTK': comparisons.append((r,x))
            controls(q,k,comparisons,step,b,random_rows,bands)
            print('block',b,[(round(r['energy_ratio'],3),round(r['top1_share'],3),r['mle_alpha'],r['slope_alpha']) for r,_ in comparisons],flush=True)
    assert metrics[24000]<metrics[19500] and abs(metrics[24000]-best.validation_ppl)<1e-9
    assert len(rows)==120 and len(matrices)==40 and len(vals)==9216
    a=pd.DataFrame(rows)
    for p in ['mle','slope']: a[p+'_k']=a[p+'_k'].astype('Int64')
    a['head']=a['head'].astype('Int64')
    a.to_csv(out/'fits.csv',index=False)
    a[a.role=='QTK'].to_csv(out/'Shakespeare_QK.csv',index=False)
    pd.DataFrame(vals).to_csv(out/'Shakespeare_QK_spectra.csv',index=False)
    pd.DataFrame(bands).to_csv(out/'null_bands.csv',index=False)
    pd.DataFrame(random_rows).to_csv(out/'rotations.csv.gz',index=False)
    np.savez_compressed(out/'QK_operators.npz',**matrices)
    pd.DataFrame(checks).to_csv(out/'identity.csv',index=False)
    manifest=dict(seed=1340,validation_ppl=metrics,primary_step=24000,state_hashes=STATES,
        model='4 blocks / 4 heads / width 128 / 32 per head / no bias',ww=ww.__version__,
        ww_commit=WW_SHA,numpy=np.__version__,scipy=scipy.__version__,seed_rotations=SEED,
        draws_per_block=DRAWS,score_error_max=max(t['score_error'] for t in checks),
        rows=len(rows),mle_valid=int(a.mle_alpha.count()),slope_valid=int(a.slope_alpha.count()))
    print(json.dumps(manifest,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['best','early','selection','out']:p.add_argument('--'+key,type=Path,required=True)
    main(p.parse_args())
