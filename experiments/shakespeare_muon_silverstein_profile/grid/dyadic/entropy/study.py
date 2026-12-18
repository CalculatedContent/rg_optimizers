"""Locate low-entropy prefixes, score prespecified fitted ranks and run controls.

From grid/ use OPENBLAS_NUM_THREADS=1 python dyadic/entropy/study.py.
Requires vectors/load.py, reference.json, vector chunks, native tail results,
reduced real Silverstein grid winners and screen_controls.csv.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

D=Path(__file__).resolve().parent
ROOT=D.parent
OUT=D/'out'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'vectors'))
from load import load
REF=json.loads((ROOT/'vectors'/'reference.json').read_text())
METHODS=['MLE_native','Slope_native','AD','drop2','dyadic','fixed_eighth','fixed_quarter','fixed_half']
SIL=['AD','drop2','dyadic']
MIN=5
N=128
TRUTHS={'separated':(2.5,32,6.),'offgrid':(3.25,29,4.7),'overlap':(2.,6,1.2),
        'MP':(-1.,0,1.),'two_atom':(0.,32,6.)}
def save(name,data):
    if not isinstance(data,pd.DataFrame):data=pd.DataFrame(data)
    kw=dict(float_format='%.9g',index=False)
    if name.endswith('.gz'):kw.update(compression={'method':'gzip','mtime':0})
    data.to_csv(OUT/name,**kw)

def scale(v):
    return (v-v.mean())/max(v.std(),1e-12)
def curve(z):
    n=len(z)
    k=np.arange(MIN,n-MIN+1)
    den=np.sqrt(k*(n-k)/(n-1))
    s=np.r_[0.,np.cumsum(np.tile(z,2))]
    observed=s[k]/den
    j=int(observed.argmax())
    # Maximum over all allowed cuts for every paired cyclic offset, in blocks.
    peaks=np.empty(n)
    for start in range(0,n,128):
        shift=np.arange(start,min(start+128,n))[:,None]
        peaks[start:start+len(shift)]=((s[shift+k]-s[shift])/den).max(axis=1)
    p=np.mean(peaks>=observed[j]-1.e-9)
    return dict(k=int(k[j]),stat=observed[j],p=p,prefix=s)
def rank_check(c,k,n):
    s=c['prefix']
    dist=s[k:k+n]-s[:n]
    return float(dist[0]/np.sqrt(k*(n-k)/(n-1))),float(np.mean(dist>=dist[0]-1.e-9))
def evidence(t,choices):
    h=t['entropy']
    n=h.shape[1]
    assert n>=20 and h.shape==(2,n) and np.isfinite(h).all()
    flags=h<np.array([REF[str(d)]['entropy'][0] for d in t['dimension']])[:,None]
    # Low entropy has high rank score. Ranking protects against extreme coordinates.
    z=np.stack([scale(-rankdata(v)) for v in h])
    cuts=[curve(v) for v in [z[0],z[1],scale(z.sum(0))]]
    U,V,C=cuts
    def contrast(k):
        w=min(8,k,n-k)
        out={}
        for i,side in enumerate(['u','v']):
            out[side+'_top']=float(flags[i,:k].mean())
            out[side+'_delta']=float(h[i,k:].mean()-h[i,:k].mean())
            out[side+'_local']=float(h[i,k:k+w].mean()-h[i,k-w:k].mean())
            out[side+'_rankp']=rank_check(cuts[i],k,n)[1]
            for metric in ['pr_normalized','ww_localization']:
                a=t[metric][i]
                out[side+'_'+metric+'_ratio']=float(a[:k].mean()/a[k:].mean())
        out['stat'],out['rankp']=rank_check(C,k,n)
        out['low']=int(max(out['u_top'],out['v_top'])>=.1)
        out['local']=int(out['u_local']+out['v_local']>0)
        return out
    q=C['k']
    cp=contrast(q)
    # A peak can result from a gradient. Require a lower-entropy neighborhood
    # on its high-eigenvalue side plus an absolute low-H signal on at least one side.
    has_change=C['p']<=.05 and cp['local'] and cp['low']
    enrich=flags.mean(axis=1).max()>=.1
    category=('change' if has_change else 'diffuse_or_unresolved' if enrich else 'weak')
    s=dict(n=n,category=category,k=q,p=C['p'],u_k=U['k'],v_k=V['k'],u_p=U['p'],v_p=V['p'],
           u_rate=flags[0].mean(),v_rate=flags[1].mean(),v_at_u=rank_check(V,U['k'],n)[1],
           u_at_v=rank_check(U,V['k'],n)[1],**cp)
    scored={}
    for method,k in choices.items():
        r=dict(rank=k,eligible=int(MIN<=k<=n-MIN))
        if r['eligible']:
            d=contrast(k)
            r.update(d)
            r['distance']=abs(np.log2(k/q))
            r['aligned']=int(has_change and r['distance']<=.5+1.e-9)
            r['rank_signal']=int(r['rankp']<=.05 and r['low'])
            r['supported']=int(r['aligned'] and r['rank_signal'])
        scored[method]=r
    return s,scored
def matrices():
    out={}
    for method in SIL:
        frame=pd.read_csv(ROOT/'out'/('matrices_'+method+'.csv'))
        for row in frame.itertuples():
            out.setdefault(row.label,{})[method]=(round(row.k),row.alpha)
    meta=frame.set_index('label')
    sim=pd.read_csv(ROOT/'out'/'screen_controls.csv')
    for row in sim[sim.rule.isin(SIL)].itertuples():
        out.setdefault(row.label,{})[row.rule]=(round(row.k),row.alpha)
    for method in METHODS[:2]:
        frame=pd.read_csv(ROOT/'tail'/'out'/(method+'.csv.gz'))
        for row in frame.query("status=='ok' and suite!='add'").itertuples():
            out[row.label][method]=(round(row.rank),row.alpha)
    return out,meta,sim.set_index(['label','rule'])
def synthetic():
    # Match grid/search.py and random_tail.py. Draw the unused held-out partner
    # between cases to preserve the training sequence.
    rg=np.random.default_rng(734811)
    def haar(n):
        a,r=np.linalg.qr(rg.standard_normal((n,n)))
        return a*np.sign(np.diag(r))
    def patch(k):
        qr=np.zeros((N,N))
        qr[:k,:k]=haar(k);qr[k:,k:]=haar(N-k)
        return qr
    def metrics(u,v):
        x=np.stack([u.T,v.T])
        p=x*x
        return dict(dimension=[N,N],entropy=-(p*np.log(np.maximum(p,1.e-300))).sum(2)/np.log(N),
                    pr_normalized=1/(N*(p*p).sum(2)),ww_localization=np.abs(x).sum(2)/np.abs(x).max(2))
    for suite,seed in [('mid',934202),('rnd',934203)]:
        rng=np.random.default_rng(seed)
        for design,(a,k,t) in TRUTHS.items():
            if suite=='rnd' and a<=1:continue
            def draw():
                tau=np.ones(N)
                if k:
                    if suite=='rnd':tau[-k:]=t*(1+rng.pareto(a-1,k))
                    elif a>1:tau[-k:]=t*(1-(np.arange(k)+.5)/k)**(-1/(a-1))
                    else:tau[-k:]=t
                return rng.standard_normal((N,N))*np.sqrt(tau/N)
            for rep in range(16):
                w=draw();draw()
                u,s,vt=np.linalg.svd(w,full_matrices=False)
                name=f'{suite}:{design}:{rep}'
                assert np.allclose(s[::-1]**2,np.linalg.eigvalsh(w@w.T),rtol=1.e-6,atol=1.e-8)
                yield name,design,'covariance',metrics(u,vt.T)
                # Independent Haar right rotation changes basis while preserving eigenvalues.
                yield name,design,'rotated',metrics(u,haar(N))
                if k:
                    yield name,design,'planted',metrics(patch(k),patch(k))
def analysis():
    params,meta,sim=matrices()
    vec=load()
    rec=[];rows=[];excluded=[];comparisons=[]
    def run(label,t,experiment,group,role):
        n=t['entropy'].shape[1]
        if n<20 or not np.isfinite(t['entropy']).all():
            excluded.append(dict(label=label,reason='tiny' if n<20 else 'incomplete'))
            return
        choices={m:k for m,(k,a) in params[label].items()}
        for method,frac in zip(METHODS[-3:],[1/8,1/4,1/2]):choices[method]=round(frac*n)
        assert set(choices)==set(METHODS)
        s,sc=evidence(t,choices)
        info=dict(label=label,experiment=experiment,group=group,kq=int(role in ['K','Q']))
        candidates=[r for r in SIL if sc[r].get('supported',0)]
        selected=min(candidates,key=lambda r:sc[r]['distance']) if candidates else 'AD'
        rec.append(dict(**info,**s,selected=selected,confirmed=int(bool(candidates)),
                        selected_rank=choices[selected],selected_alpha=params[label][selected][1]))
        for method,r in sc.items():
            rows.append(dict(**info,n=n,method=method,category=s['category'],cp=s['k'],**r))
        if experiment!='real':
            for rule in SIL+['guided']:
                r=selected if rule=='guided' else rule
                v=sim.loc[(label,r)]
                comparisons.append(dict(**info,method=rule,selected=r,confirmed=int(bool(candidates)),
                     changed=int(r!='AD'),true_k=v.true_k,rank=v.k,rank_ae=abs(v.k-v.true_k),
                     alpha_ae=abs(v.alpha-v.true_alpha),onset_pct=100*abs(v.onset/v.true_onset-1),
                     test_KS=v.test_KS,cp_ae=abs(s['k']-v.true_k),detected=int(s['category']=='change')))
    for label,t in sorted(vec.items()):
        md=meta.loc[label]
        run(label,t,'real',md.family,md.role)
    for label,design,experiment,t in synthetic():run(label,t,experiment,design,None)
    save('excluded.csv',excluded)
    df=pd.DataFrame(rec)
    save('changes.csv.gz',df)
    rank=pd.DataFrame(rows)
    for method,q in rank.groupby('method'):save(method+'.csv.gz',q)
    comp=pd.DataFrame(comparisons)
    save('controls.csv.gz',comp)
    summarize(df,rank,comp)
def summarize(df,rank,comp):
    summaries=[];agreement=[]
    for key,frame in df.groupby('experiment'):
        rr=rank[rank.experiment==key]
        for g,p in [('all',frame),*frame.groupby('group')]+([('KQ',frame[frame.kq==1]),('other',frame[frame.kq==0])] if key=='real' else []):
            change=p.category=='change'
            summaries.append(dict(experiment=key,group=g,matrices=len(p),change=change.sum(),
               diffuse=(p.category=='diffuse_or_unresolved').sum(),weak=(p.category=='weak').sum(),
               u_scan=(p.u_p<=.05).sum(),v_scan=(p.v_p<=.05).sum(),
               u_cross=((p.u_p<=.05)&(p.v_at_u<=.05)).sum(),v_cross=((p.v_p<=.05)&(p.u_at_v<=.05)).sum(),
               median_change_fraction=(p.k[change]/p.n[change]).median(),
               any_confirmed=p.confirmed.sum(),switched=(p.selected!='AD').sum()))
            sub=rr[rr.label.isin(p.label)]
            eligible=sub.groupby('label').eligible.min()
            shared=set(eligible[eligible==1].index)
            for method,q in sub.groupby('method'):
                both=q[q.label.isin(shared)]
                changed=both[both.category=='change']
                agreement.append(dict(experiment=key,group=g,method=method,n=len(q),eligible=q.eligible.sum(),
                    rank_signal=q.rank_signal.sum(),supported=q.supported.sum(),shared=len(both),shared_signal=both.rank_signal.sum(),
                    shared_changes=len(changed),shared_support=changed.supported.sum(),median_rank_distance=changed.distance.median(),
                    median_u_PR_ratio=both.u_pr_normalized_ratio.median(),median_v_PR_ratio=both.v_pr_normalized_ratio.median()))
    save('summary.csv',summaries);save('agreement.csv',agreement)
    pareto=comp[comp.alpha_ae.notna()].copy()
    pareto['suite']=pareto.label.str.split(':').str[0]
    results=pd.concat([pareto,pareto.assign(group='all'),pareto.assign(group='all',suite='both')]).groupby(['experiment','suite','group','method'])
    test=results.agg(n=('label','size'),change=('detected','sum'),confirmed=('confirmed','sum'),moved=('changed','sum'),
               k_mae=('rank_ae','mean'),alpha_mae=('alpha_ae','mean'),mean_pct=('onset_pct','mean'),median_pct=('onset_pct','median'),
               mean_test_KS=('test_KS','mean'),cp_mae=('cp_ae','mean')).reset_index()
    save('recovery.csv',test)
    print(pd.DataFrame(summaries).query('group in ["all","KQ"]').to_string(index=False),flush=True)
    print(test.query('suite=="both"').to_string(index=False),flush=True)
if __name__=='__main__':analysis()
