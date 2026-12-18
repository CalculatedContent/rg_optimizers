"""Does vector localization help predict held-out truncation damage after accounting for energy?"""
from weights import HERE
import numpy as np
import pandas as pd

def ridge(x,y,w,z,lam=.01):
    # Mean weighted squared validation error plus lam times squared standardized coefficients.
    w=w/w.sum()
    center=w@x
    scale=np.maximum(np.sqrt(w@((x-center)**2)),1.e-10)
    a=(x-center)/scale
    b=(z-center)/scale
    mu=w@y
    coef=np.linalg.solve((a.T*w)@a+lam*np.eye(x.shape[1]),(a.T*w)@(y-mu))
    return mu+b@coef

def evaluate():
    d=pd.read_csv(HERE/'refined_replay.csv.gz')
    meta=pd.read_csv(HERE/'refined_plan.csv.gz').drop_duplicates('label')[['label','group','seed','stage','role','block']]
    d=d.merge(meta,on='label',validate='many_to_one')
    d['family']=d.group.str.split('-').str[0]
    d['base_rank']=d['rank']/128.
    d['log_energy']=np.log10(np.maximum(1.-d.retained_energy,1.e-12))
    d['y_train']=np.log10(d.validation_panel_nll_delta.abs()+1.e-6)
    d['y_test']=np.log10(d.test_panel_nll_delta.abs()+1.e-6)
    d['q_role']=(d.role=='Q').astype(float)
    d['final']=(d.stage=='final').astype(float)
    mask=d['rank'].between(1,127)
    print('excluded endpoint interventions',(~mask).sum())
    d=d[mask].copy()
    d['wt']=1./d.groupby('label').label.transform('size')
    base=['q_role','final','block','base_rank','log_energy']
    vectors=[side+'_'+stat+'_'+subset for side in ['u','v'] for subset in ['keep','omit'] for stat in ['entropy','pr_norm','max_mass']]
    assert np.isfinite(d[base+vectors].to_numpy()).all()
    parts=[]
    for (family,seed),g in d.groupby(['family','seed']):
        train=d[(d.seed!=seed)&((d.family==family) if family!='Muon' else (d.family!='Muon'))]
        assert not set(train.label)&set(g.label)
        z=g[['label','rank','group','family','seed','stage','y_test']].copy()
        for name,cols in [('base',base),('vectors',base+vectors)]:
            pred=ridge(train[cols].to_numpy(),train.y_train.to_numpy(),train.wt.to_numpy(),g[cols].to_numpy())
            z['pred_'+name]=pred
            z['error_'+name]=(z.y_test-pred).abs()
        parts.append(z)
    p=pd.concat(parts)
    p.to_csv(HERE/'vector_predictions.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    per_matrix=p.groupby(['family','seed','label'])[['error_base','error_vectors']].mean().reset_index()
    stats=[]
    for name,q in [('all',per_matrix),*per_matrix.groupby('family'),*((f'{a}-{b}',m) for (a,b),m in per_matrix.groupby(['family','seed']))]:
        before=q.error_base.mean();after=q.error_vectors.mean()
        stats.append(dict(cohort=name,matrices=len(q),log10_MAE_base=before,log10_MAE_vectors=after,
            percent_error_reduction=100*(1.-after/before),matrix_improved=int((q.error_vectors<q.error_base).sum())))
    t=pd.DataFrame(stats)
    t.to_csv(HERE/'vector_gain.csv',index=False)
    print(t.round(4).to_string(index=False))

if __name__=='__main__':evaluate()
