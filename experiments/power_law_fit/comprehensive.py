"""Paired all-estimator spectral and functional audit. Never select using alpha=2."""
import argparse, hashlib, json, csv, math, traceback
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import grid, distinct, population_evt as evt
from pilot import ww_reference, weights
from benchmark_diagnostics import (vector_entropy_profile, vector_entropy_metrics,
    spectral_selection_metrics, bootstrap_mc_se, tail_classification_metrics)

def ks(u):
    u=np.sort(np.clip(u,0,1)); n=len(u)
    return float(max(np.max(np.arange(1,n+1)/n-u),np.max(u-np.arange(n)/n))) if n else np.nan

def pl(y):
    y=np.sort(y); z=np.log(y[1:]/y[0])
    return 1+len(z)/z.sum() if len(z)>=5 and z.sum()>0 else np.nan

def tail_test(y,rng,B):
    # Conditional iid test: cutoff and membership held fixed, exponent refitted.
    # NOT a post-selection or correlated-eigenvalue p-value.
    y=np.sort(y); z=np.log(y[1:]/y[0]); n=len(z)
    if n<7 or z.sum()<=0:return {}
    a=1+n/z.sum(); d=ks(-np.expm1(-(a-1)*z))
    sim=rng.exponential(1/(a-1),size=(B,n)); sim.sort(axis=1)
    rates=n/sim.sum(axis=1); u=-np.expm1(-rates[:,None]*sim)
    j=np.arange(1,n+1)/n
    ds=np.maximum((j-u).max(axis=1),(u-(j-1/n)).max(axis=1))
    aa=1+rates
    # Same conditional log observations for all alternative likelihoods.
    L=z[-1]*(1+1e-8)
    ll=(n*np.log(a-1)-(a-1)*z.sum())
    def finite_nll(b):
        return -(n*np.log(b)-(b*z).sum()-n*np.log(-np.expm1(-b*L)))
    b=minimize_scalar(finite_nll,bounds=(1e-5,20),method='bounded')
    # Profile upper endpoint at observed maximum; diagnostic, not regular LRT.
    return dict(tail_aux_alpha=a,tail_aux_ks=d,tail_iid_fixed_cutoff_p=float((1+np.sum(ds>=d))/(B+1)),
        tail_iid_bootstrap_reps=B,tail_alpha_ci_low=float(np.quantile(aa,.025)),tail_alpha_ci_high=float(np.quantile(aa,.975)),
        tail_finite_profile_alpha=1+b.x,tail_finite_endpoint=y[-1],tail_finite_profile_ll_gain=float(-b.fun-ll),
        tail_logspan=float(L),tail_aux_n=n)

def all_fits(x,shape,loc,fast=False):
    out=[]
    configs=grid.NULLS+grid.CONFIGS
    if fast:configs=configs[::12]
    for cfg in configs:
        method='grid:'+ '__'.join(cfg)
        try:
            r=grid.fit(x,shape,cfg)
            r=dict(r or {},method=method,status='ok' if r and r.get('converged') else 'unresolved')
        except Exception as e:r=dict(method=method,status='error',error=str(e))
        out.append(r)
    for prefix,mod in [('distinct',distinct),('evt',evt)]:
        if fast:continue
        for r in mod.fit_all(x,shape,loc):
            out.append(dict(r,method=prefix+':'+r['method']))
    r=ww_reference(x[x>0]);out.append(dict(r,method='MLE',status='ok' if r['k'] else 'unresolved',indices=list(range(r['k']))))
    return out

def selected(r,n):
    ids=r.get('posterior_indices',r.get('indices'))
    if ids is None:ids=range(int(r.get('k') or 0))
    return tuple(sorted(set(int(i) for i in ids if 0<=int(i)<n)))

def energy(x):
    if len(x)<8 or x.min()<=0 or x.max()<=x.min():return {}
    edges=np.linspace(np.log(x.min()),np.log(x.max()),min(9,max(4,len(x)//5))+1)
    e=np.histogram(np.log(x),edges,weights=x)[0]/np.diff(edges)
    centers=(edges[:-1]+edges[1:])/2
    good=e>0
    res=dict(energy_log_bins=len(e),energy_empty_bins=int((~good).sum()),
             energy_logbin_cv=float(e.std()/e.mean()),energy_logbin_values=e.tolist(),energy_logbin_edges=edges.tolist())
    if good.sum()>=3:
        slope,intercept=np.polyfit(centers[good],np.log(e[good]),1)
        res.update(energy_slope=float(slope),energy_alpha=float(2-slope),
            energy_logbin_rmse=float(np.sqrt(np.mean((np.log(e[good])-intercept-slope*centers[good])**2))))
    return res

def diag(x,ids,r,gauge,original,shape,cache,rng,B):
    n=len(x); ix=np.array(ids,dtype=int); keep=np.zeros(n,bool);keep[ix]=True
    tail=x[keep];bulk=x[~keep];tail=tail[tail>0];bulk=bulk[bulk>0]
    tot=original.sum(); a=r.get('alpha'); k=len(ids); q=r.get('q');mu=r.get('bulk_mean')
    pop=r.get('rank_convention')=='population_fraction_proxy' or r.get('population_alpha') is not None
    if pop:a=None
    o=dict(selected_rank=k,alpha_esd=a,alpha_population=r.get('population_alpha'),tail_fraction=k/n,
        energy_tail_fraction=float(tail.sum()/tot),energy_bulk_fraction=float(bulk.sum()/tot),
        energy_excluded_fraction=float(1-x.sum()/tot),top_ratio=float(original[0]/original[1]) if len(original)>1 and original[1]>0 else None,
        top_gap_pct=float(100*(original[0]/original[1]-1)) if len(original)>1 and original[1]>0 else None,
        top_energy_fraction=float(original[0]/tot),original_gauge=gauge,
        Q_geometry=max(shape)/min(shape),Q_effective=1/q if q and q>0 else None,
        bulk_mode_count=len(bulk),bulk_mean_observed=float(bulk.mean()) if len(bulk) else None,
        bulk_mean_over_original_mean=float(bulk.mean()/gauge) if len(bulk) else None)
    pos=x[x>max(original[0],1e-300)*1e-12]
    if len(pos):
        tr=np.cumsum(np.log(pos/gauge))
        crossings=np.flatnonzero((tr[:-1]>=0)&(tr[1:]<0))
        if len(crossings):
            j=int(crossings[0]); rank=j+1 if abs(tr[j])<=abs(tr[j+1]) else j+2
            o.update(erg_rank_fixed=rank,erg_gap_fixed=rank-k,erg_abs_gap_fixed=abs(rank-k))
        if len(tail):
            t=np.log(tail/gauge)
            o.update(trace_log_fixed=float(t.sum()),trace_log_per_retained_fixed=float(t.mean()),trace_log_per_matrix_fixed=float(t.sum()/len(original)))
    if len(bulk)>=4 and (not q or not mu):
        q=min(1.,len(bulk)/max(shape));mu=float(bulk.mean());o.update(bulk_auxiliary_geometry=True,Q_effective=1/q,bulk_auxiliary_mean=mu)
    if q and mu and q>0 and mu>0:
        o.update(mp_edge_lower=float(mu*(1-np.sqrt(q))**2),mp_edge_upper=float(mu*(1+np.sqrt(q))**2))
    if len(bulk)>=4 and q and mu and q>0 and mu>0:
        F=distinct.mp(np.sort(bulk),q,mu)[0];emp=(np.arange(len(F))+.5)/len(F)
        o.update(bulk_hard_ks=ks(F),bulk_hard_cvm=float(np.mean((F-emp)**2)+1/(12*len(F)**2)),
            bulk_mean_over_fit=float(bulk.mean()/mu),bulk_coverage=float(len(bulk)/n),
            bulk_outside_support=float(np.mean((bulk<mu*(1-np.sqrt(q))**2)|(bulk>mu*(1+np.sqrt(q))**2))))
    if len(tail)>=8:
        if ids not in cache:cache[ids]=tail_test(tail,rng,B)|energy(tail)
        o.update(cache[ids])
        if a is not None and np.isfinite(a) and a>1:
            y=np.sort(tail);o['tail_candidate_pareto_ks']=ks(-np.expm1(-(a-1)*np.log(y[1:]/y[0])))
            if 'energy_slope' in o:o['energy_rg_slope_residual']=o['energy_slope']-(2-a)
        # Local cutoff sensitivity, auxiliary Pareto, no claim this is a physical beta function.
        al=[pl(x[:j]) for j in sorted(set(max(8,min(len(pos),round(k*f))) for f in (.8,.9,1,1.1,1.2)))]
        valid=np.array(al)[np.isfinite(al)]
        if len(valid):o.update(cutoff_aux_alpha_sd=float(valid.std()),cutoff_aux_alpha_range=float(np.ptp(valid)))
        if mu and mu>0:o['bulk_gauge_trace_log_per_retained']=float(np.log(tail/mu).mean())
    return o

def audit(lam,shape,loc,meta,rng,B,truth=None,fast=False,func=None,entropy=None,fit_provider=None):
    order=np.argsort(lam)[::-1]; original=np.asarray(lam)[order]; gauge=float(original.mean())
    if gauge<=0:return []
    truth=np.asarray(truth)[order] if truth is not None else None
    loc=np.asarray(loc)[order] if loc is not None else None
    if entropy is not None:
        entropy=dict(entropy,left=np.asarray(entropy['left'])[order],right=np.asarray(entropy['right'])[order])
    out=[]
    for omit in (0,1):
        x=original[omit:]; sh=(min(shape)-omit,max(shape))
        if len(x)<2:continue
        cache={}
        fits=(fit_provider or all_fits)(x,sh,None if loc is None else loc[omit:],fast)
        base=next(r for r in fits if r['method']=='MLE')
        for r in fits:
            ids=selected(r,len(x)); o=diag(x,ids,r,gauge,original,shape,cache,rng,B)
            a=o.get('alpha_esd'); ap=o.get('alpha_population')
            ta=meta.get('truth_alpha');tp=meta.get('truth_population_alpha')
            if ta is not None and a is not None and np.isfinite(a):
                o['alpha_abs_error']=abs(a-ta)
                o['alpha_signed_error']=float(a-ta)
                o['alpha_squared_error']=float((a-ta)**2)
                lo,hi=o.get('tail_alpha_ci_low'),o.get('tail_alpha_ci_high')
                if lo is not None and hi is not None:o['tail_aux_ci_covers_truth']=bool(lo<=ta<=hi)
                if base.get('alpha') is not None:o['paired_mle_error_delta']=abs(a-ta)-abs(base['alpha']-ta)
            if tp is not None and ap is not None:o['population_alpha_abs_error']=abs(ap-tp)
            if truth is not None:
                t=truth[omit:]==1; p=np.zeros(len(x),bool);p[list(ids)]=True
                ntrue=int(t.sum());hit=int((p&t).sum());o.update(truth_k=ntrue,rank_abs_error=abs(len(ids)-ntrue),tail_f1=2*hit/max(1,int(p.sum())+ntrue),top_truth_label=int(truth[0]))
            orig_ids=tuple(i+omit for i in ids)
            o.update(spectral_selection_metrics(original,orig_ids))
            if entropy is not None:o.update(vector_entropy_metrics(entropy,orig_ids))
            if truth is not None:o.update(tail_classification_metrics(truth[omit:],ids))
            if o.get('tail_iid_fixed_cutoff_p') is not None:
                p=o['tail_iid_fixed_cutoff_p']
                o['tail_iid_bootstrap_mc_se']=bootstrap_mc_se(p,o.get('tail_iid_bootstrap_reps'))
                o['tail_iid_reject_05']=bool(p<.05)
            o['intervention_indices']=list(orig_ids)
            if func is not None and r.get('status')=='ok':
                o.update(func(orig_ids))
                if omit:o.update({'retain_top_'+k:v for k,v in func((0,)+orig_ids).items()})
                for delta in (-.1,.1):
                    rank=max(1,min(len(x),round(len(ids)*(1+delta))))
                    o.update({('rank_minus_' if delta<0 else 'rank_plus_')+k:v for k,v in func(tuple(range(omit,omit+rank))).items()})
            elif func is not None:o['functional_status']='unsupported_or_unresolved'
            out.append({**meta,**r,**o,'omit_top':omit,'fit_M':sh[0],'fit_N':sh[1],'original_M':min(shape),'original_N':max(shape)})
    return out

def synthetic(args,rng):
    m,n=args.shape
    cases=['pure_mp','lognormal','spike_only','overlap','separated','deep_overlap','smooth','finite','finger','collapse','additive_matrix','covariance','nonpareto_covariance'] if args.case=='all' else [args.case]
    for split,seed in [('calibration',args.seed),('holdout',args.seed+100000)]:
        rng=np.random.default_rng(seed)
        for case in cases:
            null=case in ('pure_mp','lognormal','spike_only','nonpareto_covariance')
            for a in ([None] if null else grid.ALPHAS):
                for trial in range(args.reps):
                    meta=dict(cohort='synthetic',split=split,seed=seed,trial=trial,case=case,control='original',truth_alpha=a)
                    if case in ('additive_matrix','covariance','nonpareto_covariance'):
                        k=max(4,int(m*(.1,.2,.4)[trial%3]));G=rng.normal(size=(m,n))/np.sqrt(n)
                        if case=='additive_matrix':
                            U=np.linalg.qr(rng.normal(size=(m,k)))[0]; V=np.linalg.qr(rng.normal(size=(n,k)))[0]
                            s=np.sqrt(2*(1+rng.pareto(a-1,k))); W=G+(U*s)@V.T
                            meta.update(truth_alpha=None,truth_signal_alpha=a)
                        else:
                            t=rng.lognormal(0,1,k) if null else 1+rng.pareto(a-1,k)
                            W=np.sqrt(np.r_[np.ones(m-k),t])[:,None]*G
                            meta.update(truth_alpha=None,truth_population_alpha=a)
                        U,s,V=np.linalg.svd(W,full_matrices=False);lam=s*s;truth=None
                    else:
                        lam,truth=grid.generate(rng,m,n,case,a)
                        U=np.linalg.qr(rng.normal(size=(m,m)))[0];V=np.linalg.qr(rng.normal(size=(n,m)))[0].T
                        W=(U*np.sqrt(lam))@V
                    loc=np.maximum(distinct.loc_z(U),distinct.loc_z(V.T))
                    meta['matrix_id']=f'{split}:{seed}:{case}:{a}:{trial}:{m}x{n}'
                    meta['matrix_sha256']=hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest()
                    yield audit(lam,W.shape,loc,meta,rng,args.bootstrap,truth,args.fast,entropy=vector_entropy_profile(U,V))

def real(args,rng):
    from functional_audit import evaluator
    paths=sorted(p for p in args.inputs.rglob('*.npz') if p.name in ('initial.npz','early.npz','best.npz','endpoint.npz','final.npz'))
    if not paths:raise RuntimeError('no checkpoint files')
    for ck in paths:
        ev=None
        for name,w in weights(ck):
            key=str(ck.relative_to(args.inputs))+'|'+name
            if int(hashlib.sha256(key.encode()).hexdigest(),16)%args.shards!=args.shard:continue
            # Keep the original random stream even on a partial restart. Earlier
            # matrices still consume the same fit/shuffle draws, without inference.
            needed = getattr(args, 'only', None) is None or args.cohort+'|'+key in args.only
            if needed and args.functional and ev is None:
                ev=evaluator(args,ck)
            U,s,V=np.linalg.svd(w.astype(float),full_matrices=False);lam=s*s
            loc=np.maximum(distinct.loc_z(U),distinct.loc_z(V.T))
            meta=dict(cohort=args.cohort,checkpoint=str(ck.relative_to(args.inputs)),matrix=name,matrix_id=args.cohort+'|'+key,control='original')
            f=ev.intervention(name,w,U,s,V) if needed and ev else None
            meta['matrix_sha256']=hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()
            original=audit(lam,w.shape,loc,meta,rng,args.bootstrap,fast=args.fast,func=f,entropy=vector_entropy_profile(U,V))
            controls=[];ds=[]
            for i in range(args.shuffles):
                Z=rng.permutation(w.ravel()).reshape(w.shape)
                u,t,v=np.linalg.svd(Z.astype(float),full_matrices=False)
                z=t*t
                ds.append(ks(distinct.mp(np.sort(z),min(w.shape)/max(w.shape),z.mean())[0]))
                controls.extend(audit(t*t,w.shape,np.maximum(distinct.loc_z(u),distinct.loc_z(v.T)),dict(meta,control='entry_shuffle',shuffle=i,matrix_sha256=hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()),rng,args.bootstrap,fast=args.fast,entropy=vector_entropy_profile(u,v)))
            if not needed:continue
            for r in original:
                match=[v for v in controls if v['method']==r['method'] and v['omit_top']==r['omit_top']]
                if match:
                    valid=[v for v in match if v.get('status')=='ok']
                    if valid:
                        r['shuffle_tail_fraction_mean']=float(np.mean([v['tail_fraction'] for v in valid]))
                        r['shuffle_tail_rank_p']=(1+sum(v['selected_rank']>=r['selected_rank'] for v in valid))/(1+len(valid))
                    r['shuffle_successes']=len(valid);r['shuffle_reps']=len(match)
            # Compute physical matrix randomization distance independently of estimator.
            for r in original:
                if ds:r.update(randomized_mp_ks_mean=float(np.mean(ds)),randomized_mp_ks_sd=float(np.std(ds)),randomized_mp_ks_max=float(np.max(ds)))
            yield original+controls
            print('matrix',key,'rows',len(original),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--shape',nargs=2,type=int);p.add_argument('--case',default='overlap');p.add_argument('--seed',type=int,default=41221)
    p.add_argument('--reps',type=int,default=3);p.add_argument('--bootstrap',type=int,default=199);p.add_argument('--shuffles',type=int,default=8)
    p.add_argument('--inputs',type=Path);p.add_argument('--evaluation',type=Path);p.add_argument('--source',type=Path);p.add_argument('--cohort',default='unknown')
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--functional',action='store_true');p.add_argument('--fast',action='store_true')
    p.add_argument('--only',type=Path,help='JSON list of missing matrix IDs within the same original shard')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.only is not None:
        a.only=set(json.loads(a.only.read_text()))
        if not a.only or a.shape:raise ValueError('--only needs real matrix IDs')
    rng=np.random.default_rng(a.seed); batches=synthetic(a,rng) if a.shape else real(a,rng)
    # Stream results, preserving completed matrices on failure or timeout.
    with (a.out/'fits.jsonl').open('w') as f:
        for rows in batches:
            for r in rows:f.write(json.dumps(r,default=lambda x:x.item() if hasattr(x,'item') else str(x),allow_nan=True)+'\n')
            f.flush()
            if a.only is not None and rows:
                a.only.remove(rows[0]['matrix_id'])
                if not a.only:break
    if a.only:raise ValueError(f'Missing requested matrices: {a.only}')
    rows=[json.loads(l) for l in (a.out/'fits.jsonl').read_text().splitlines()]
    if rows:
        with (a.out/'fits.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));writer.writeheader();writer.writerows(rows)
    print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
