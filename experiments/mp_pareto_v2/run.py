"""Use the shared benchmark on a new, fixed method panel.

Matrix generation and shuffling use the original recipes and their own RNG.
Diagnostic bootstraps have independent deterministic streams; no estimator can
change the subsequent matrix inputs. Synthetic v2 IDs distinguish these
regenerated matrices from old, estimator-dependent RNG sequences.
"""
import hashlib
import numpy as np
import estimators as e
import comprehensive as c
import grid
import functional_audit

_original_evaluator=functional_audit.evaluator

class UnavailableReplay:
    def __init__(self,error):self.error=str(error)
    def intervention(self,*args):
        return lambda ids:dict(functional_status='unavailable',functional_error=self.error)

def safe_evaluator(args,ck):
    try:return _original_evaluator(args,ck)
    except Exception as exc:
        print('FUNCTIONAL REPLAY UNAVAILABLE',ck,repr(exc),flush=True)
        return UnavailableReplay(exc)

functional_audit.evaluator=safe_evaluator
_original_audit=c.audit

def probability_order(row,x):
    if row.get('posterior_rank_order') is not None and not row.get('gap_gate'):
        order=list(row['posterior_rank_order'])
        return order+[i for i in range(len(x)) if i>=len(order)],'posterior_probability'
    if row['method'] in ('hard_mp_slope','soft_mp_slope') and row.get('alpha') is not None:
        q,mu,t,pi=(row.get(k) for k in ('q','bulk_mean','tail_onset','tail_weight'))
        if all(v is not None for v in (q,mu,t,pi)):
            _,b=grid.mp_values(x,q,mu)
            _,d=grid.tail_values(x,'sharp' if row['method']=='hard_mp_slope' else 'soft',row['alpha'],t,1.)
            den=(1-pi)*b+pi*d
            p=np.divide(pi*d,den,out=np.zeros_like(d),where=den>0)
            return np.argsort(-p,kind='stable').tolist(),'posterior_probability'
    ids=c.selected(row,len(x))
    return list(ids)+[i for i in range(len(x)) if i not in ids],'selected_then_singular_value'

def audit(lam,shape,loc,meta,rng,B,truth=None,fast=False,func=None,entropy=None,fit_provider=None):
    meta=dict(meta)
    if meta.get('cohort')=='synthetic':
        meta['legacy_recipe_id']=meta['matrix_id']
        meta['matrix_id']='v2:'+meta['matrix_id']
    key='|'.join(str(meta.get(k,'')) for k in ('matrix_id','control','shuffle'))
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
    diag_rng=np.random.default_rng(seed)
    rows=_original_audit(lam,shape,loc,meta,diag_rng,B,truth,False,func,
                         entropy,fit_provider=e.fit_all)
    original=np.sort(np.asarray(lam,float))[::-1]
    for omit in (0,1):
        group=[r for r in rows if r['omit_top']==omit]
        if not group:continue
        ref=next(r for r in group if r['method']=='MLE')
        x=original[omit:]
        for r in group:
            a,b=r.get('alpha_esd'),ref.get('alpha_esd')
            r['selected_rank_delta_mle']=r['selected_rank']-ref['selected_rank']
            if a is not None and b is not None:r['alpha_delta_mle']=float(a-b)
            r['mle_reference_rank']=ref['selected_rank']
            if func is None or r.get('status')!='ok':continue
            k=r['selected_rank']
            # Identical rank, top-k intervention: separate rank effects from mode selection.
            top=func(tuple(range(omit,omit+k)))
            r.update({'same_rank_top_'+key:v for key,v in top.items()})
            if ref.get('status')=='ok':
                kr=ref['selected_rank']
                order,convention=probability_order(r,x)
                chosen=tuple(sorted(i+omit for i in order[:kr]))
                r['matched_mle_rank_convention']=convention
                r.update({'matched_mle_rank_'+key:v for key,v in func(chosen).items()})
    return rows

c.audit=audit
if __name__=='__main__':c.main()
