"""Known six-direction projections and an orthogonal control on the paired simulations.

Use only after generating grid tables. If refined.csv.gz exists, include all complete
continuous fits. No vectors enter model selection or establish the presence of a tail.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from experiment import draw,SEED,SCENARIOS
HERE=Path(__file__).resolve().parent

def matrices(seed,n):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,seed,0]))
    noise=rng.standard_normal((128,384))[:,:n]/np.sqrt(n)
    jitter=rng.uniform(.95,1.05,size=122)
    E=rng.exponential(size=6)
    L=2*E/(1+np.sqrt(1+.16*E))
    original=dict(draw(seed,0,n))
    for scenario in SCENARIOS:
        pop=np.ones(128)
        if scenario in ('jitter','both'):pop[:122]=jitter
        if scenario!='MP':pop[122:]=1.2*np.exp(L if scenario in ('curve','both') else E)
        yield scenario,noise*np.sqrt(pop[:,None]),original[scenario]

def descriptors(B):
    p=B**2
    np.testing.assert_allclose(p.sum(axis=0),1.,rtol=1e-10)
    entropy=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=0)/np.log(B.shape[0])
    pr=1./((p*p).sum(axis=0)*B.shape[0])
    return entropy,pr

def geometry(w,x,rot):
    U,s,Vt=np.linalg.svd(w,full_matrices=False)
    lam=s**2
    np.testing.assert_allclose(lam,x[::-1],rtol=2e-8,atol=1e-11*lam[0])
    R=rot@U
    T=rot[:,122:]
    # Do not regenerate V after rotation. It is the same right singular basis.
    np.testing.assert_allclose((R*s)@Vt,rot@w,rtol=1e-8,atol=1e-11*np.sqrt(lam[0]))
    p=(U[122:,:]**2).sum(axis=0)
    np.testing.assert_allclose(p,((T.T@R)**2).sum(axis=0),atol=1e-11)
    assert np.isclose(p.sum(),6.)
    k=np.arange(1,129)
    prefix=np.cumsum(p)
    target=np.cumsum(lam*p)
    F=2*prefix/(6+k)
    energy=np.cumsum(lam)/np.sum(lam)
    residual=np.sqrt(np.maximum(0.,1-energy))
    np.testing.assert_allclose(np.linalg.norm(w-(U[:,:6]*s[:6])@Vt[:6])/np.linalg.norm(w),residual[5],atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(w[122:])**2,target[-1],rtol=1e-9)
    out=dict(projection_recall=prefix/6,projection_precision=prefix/k,projection_f1=F,
             projection_chance=k/128,excess_recall=prefix/6-k/128,
             signal_energy=target/target[-1],matrix_energy=energy,relative_F_error=residual)
    for side,b in [('left',U),('rotated',R),('right',Vt.T)]:
        H,P=descriptors(b)
        out[side+'_entropy']=np.cumsum(H)/k
        out[side+'_PR']=np.cumsum(P)/k
        out[side+'_boundary_entropy']=H
        out[side+'_boundary_PR']=P
    return out

def profile(g,stats):
    records=[]
    for (n,seed),d in g.groupby(['width','seed']):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,seed,2]))
        q,r=np.linalg.qr(rng.standard_normal((128,128)))
        rot=q*np.sign(np.diag(r))[None,:]
        for sc,w,x in matrices(seed,n):
            v=geometry(w,x,rot)
            for label,k in [('known_count',6),('oracle_F1',int(np.argmax(v['projection_f1']))+1)]:
                if sc=='MP' and label=='oracle_F1':continue
                records.append(dict(width=n,seed=seed,scenario=sc,stage='reference',method=label,rank=k,
                    **{name:val[k-1] for name,val in v.items()}))
            if sc=='MP':continue
            for a in d[(d.scenario==sc)&(d.status=='ok')].itertuples(index=False):
                k=int(a.rank)
                assert 0<k<=128
                np.testing.assert_allclose(x[-k],a.xmin,rtol=2e-8,atol=1e-11*x[-1])
                stats.append(dict(width=n,seed=seed,scenario=sc,stage=a.stage,method=a.method,rank=k,
                    **{name:val[k-1] for name,val in v.items()}))
    return pd.DataFrame(records)

def main(folder):
    g=pd.concat([pd.read_csv(p) for p in sorted(folder.glob('grid_*.csv.gz'))],ignore_index=True)
    g['stage']='grid'
    if (folder/'refined.csv.gz').exists():
        r=pd.read_csv(folder/'refined.csv.gz')
        assert set(g.label)==set(r.label)
        r['stage']='refine'
        g=pd.concat([g,r],ignore_index=True)
    stats=[]
    refs=profile(g,stats)
    simul=pd.DataFrame(stats)
    fields=[k for k in refs if k not in ('seed','width','method','stage','scenario')]
    for name,v in [('reference',refs),*simul.groupby('stage')]:
        v.to_csv(folder/f'vector_{name}.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
    combined=pd.concat([refs[refs.scenario!='MP'],simul],ignore_index=True)
    out=[]
    for (stage,method),a in combined.groupby(['stage','method']):
        for n,d in [('all',a),*a.groupby('width')]:
            out.append(dict(stage=stage,method=method,width=n,resolved=len(d),**d[fields].mean().to_dict()))
    sd=pd.DataFrame(out)
    sd.to_csv(folder/'projection.csv',index=False,float_format='%.9g')
    print(sd[(sd.method=='known_count')|(sd.width=='all')][['stage','method','width','resolved','rank','projection_recall','projection_precision','projection_f1','signal_energy','matrix_energy','left_entropy','rotated_entropy','right_entropy','left_PR','rotated_PR']].round(4).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=HERE)
    main(parser.parse_args().folder)
