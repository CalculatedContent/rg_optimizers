"""Independent check of the old and new ERG gaps, including absent crossings.
Inputs: the restored, unchanged atlas.json and extra.json plus the two separate packs.
"""
import hashlib, json
from pathlib import Path
import numpy as np
from audit import load, mapping, asnum, val, METHODS, D, save
from controls.replay import load as controls

def gaps(x,fit):
    """Signed first-negative crossing rank minus fitted count, for omit_top = 0."""
    k=int(float(fit['k'])); alpha=float(fit['alpha']); onset=float(fit['onset'])
    x=np.sort(x)[::-1]
    out={'old_gap':np.nan,'gap':np.nan,'first':np.nan,'last':np.nan,'why':''}
    if 0<k<=len(x):
        scaled=x/x[0]
        with np.errstate(divide='ignore'):
            arithmetic=np.cumsum(np.log(scaled)-np.log(scaled.mean()))
        found=np.flatnonzero(arithmetic[:-1]<0)
        out['old_gap']=(int(found[0])+1 if len(found) else len(x))-k
    y=x[x>1e-12*x[0]]
    if not 1<=k<=len(y):out['why']='k_outside_resolved';return out
    if not (alpha>1 and onset>0):out['why']='invalid_scale';return out
    log_g=np.log(onset)+1/(alpha-1)
    t=np.cumsum(np.log(y)-log_g)
    t[np.abs(t)<1e-9]=0.
    out['first'],out['last']=t[0],t[-1]
    idx=np.flatnonzero((t[:-1]>=0)&(t[1:]<0))
    if len(idx):out['gap']=int(idx[0])+2-k
    elif np.all(t>=0):out['why']='still_nonnegative'
    elif np.all(t<0):out['why']='negative_from_first'
    else:raise AssertionError('unexpected crossing pattern')
    return out

def check():
    cases,fits,matched,paired=load(); labels=mapping(cases)
    base={k:x for layer in ['atlas','extra'] for k,x in json.loads((D.parent/(layer+'.json')).read_text()).items()}
    assert len(base)==1768
    data=base.copy();data.update(controls())
    if (D/'additional/manifest.csv').exists():
        from additional.recover import load as trained
        data.update(trained())
        assert len(data)==1768+160+534
    checked=[];missing=[];errors=[];roundoff=[];ranks=[];ncheck=0;exact_total=0
    for c,r in cases.items():
        label=labels[c]['label']
        if label not in data:continue
        x=np.asarray(data[label],dtype='<f8')
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        exact_total+=int(digest==r['digest'])
        if labels[c]['status']=='existing':assert digest==labels[c]['canonical_digest']
        else:assert digest==r['digest']
        assert x.size==int(r['m']) and int((x>x[-1]*1e-12).sum())==int(r['resolved']),c
        assert np.isclose(x.sum()/x[-1],float(r['stable_rank']),rtol=1e-10)
        p=x[x>0]/x.sum()
        assert np.isclose(np.exp(-np.sum(p*np.log(p))),float(r['energy_effective_rank']),rtol=1e-9)
        checked.append(c)
        for name in METHODS:
            f=fits[name][c]
            if f['status']!='ok':continue
            ncheck+=1
            a=gaps(x,f)
            if f['rank_alpha']:
                h=int(float(f['tested_k']))
                assert h>=8
                # Use the original tested count. Tiny changes in separately
                # diagonalized data can move a tie at an inclusive threshold.
                z=np.log(x[::-1][:h])
                t=np.log(np.arange(1,h+1)-.5)
                slope,offset=np.polyfit(t,z,1)
                alpha_rank=1-1/slope
                rmse=np.sqrt(np.mean((z-slope*t-offset)**2))
                np.testing.assert_allclose([alpha_rank,rmse],[asnum(f['rank_alpha']),asnum(f['rank_rmse'])],
                                           rtol=1e-6,atol=1e-8)
                ranks.append((c,name,abs(alpha_rank-asnum(f['rank_alpha'])),abs(rmse-asnum(f['rank_rmse']))))
            for field in ('old_gap','gap'):
                ref=asnum(f[field])
                if not (ref==a[field] or (np.isnan(ref) and np.isnan(a[field]))):
                    # Reuse of an archived MLE alpha on a separately diagonalized
                    # Gram matrix can shift a nominal zero across the WW tolerance.
                    # Preserve the original gap and the literal replay side by side.
                    if (name=='MLE' and field=='gap' and digest!=r['digest']
                            and ref==1 and a['gap']==0):
                        k=int(asnum(f['k']));t=asnum(f['onset']);alpha=asnum(f['alpha'])
                        trace=np.cumsum(np.log(x[::-1][:k])-(np.log(t)+1/(alpha-1)))[-1]
                        alpha2=1+k/np.log(x[-k:]/t).sum()
                        again=gaps(x,dict(f,alpha=alpha2))
                        assert abs(trace)<1e-7 and abs(alpha-alpha2)<1e-11 and again['gap']==ref
                        roundoff.append(dict(case=c,label=label,k=k,archived_alpha=alpha,
                            eigenvalue_at_k=x[-k],archived_cutoff=t,relative_change=x[-k]/t-1,
                            unchanged_parameter_trace_at_k=trace,archived_gap=int(ref),
                            unchanged_parameter_gap=int(a['gap']),same_prefix_refit_alpha=alpha2,
                            same_prefix_refit_gap=int(again['gap'])))
                    else:
                        errors.append((c,name,field,ref,a[field]))
            if a['why']:
                missing.append(dict(case=c,label=label,group=r['group'],method=name,role=r['role'],
                             matched=int(c in matched),k=int(float(f['k'])),resolved=r['resolved'],
                             first_trace=val(a['first']),last_trace=val(a['last']),reason=a['why']))
    print('Cases',len(checked),'spectra bitwise identical to original',exact_total,'successful fits',ncheck,
          'unexplained mismatches',len(errors),'mixed-spectrum MLE differences',len(roundoff),'missing geometric gaps',len(missing))
    print(errors[:10]) if errors else None
    if errors:raise ValueError('mismatched ERG gaps')
    no_crossing=[r for r in missing if r['matched']]
    assert len(no_crossing)==34 and {r['case'] for r in no_crossing}==matched-paired
    assert all(r['reason']=='still_nonnegative' and r['group'].startswith('JEPA-') and r['method']=='Slope-MP' for r in no_crossing)
    assert {r['case'] for r in roundoff}=={'jepa-0096','jepa-0108'}
    save('roundoff.csv',roundoff)
    if len(checked)!=1362:raise ValueError('Additional spectra required')
    assert ncheck==3345
    save('missing_crossings.csv',missing)
    metrics=[]
    for tag in ('all','matched','complete'):
        for method in METHODS:
            rows=[(d,e) for c,m,d,e in ranks if m==method and (tag=='all' or (c in matched if tag=='matched' else c in paired))]
            metrics.append(dict(sample=tag,method=method,n=len(rows),max_rank_alpha_difference=max(r[0] for r in rows),
                                max_rank_rmse_difference=max(r[1] for r in rows)))
    save('rank_verification.csv',metrics)
if __name__=='__main__':check()
