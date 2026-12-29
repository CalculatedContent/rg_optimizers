"""Replay every archived projection using the paper's estimator definitions."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import analysis as a

src = Path("results/step-00043452")
out = Path("trajectory")
methods = list(a.METHODS[:3])
metrics = ['alpha','native_D','ks','loglog_rmse','loglog_r2','k_test','k_keep',
           'keep_fraction','energy_keep','relative_F_error','erg_gap_old','erg_gap_new',
           'stable_rank','effective_rank','participation_ratio','lambda_max']

def replay(job):
    step, name, shape, x = job
    _, rows, _ = a.metrics((name,shape,x))
    p = x[x>0]/x.sum()
    block, role = name.split('_',1)
    for r in rows:
        r.update(step=step,matrix=name,block=int(block[1:]),role=role,
                 rows=shape[0],cols=shape[1],lambda_max=x.max(),trace=x.sum(),
                 stable_rank=x.sum()/x.max(),effective_rank=np.exp(-p@np.log(p)),
                 participation_ratio=1/(p@p),top10pct_energy=p[:int(np.ceil(len(x)/10))].sum())
    return rows

def analyze():
    out.mkdir(exist_ok=True)
    hist = pd.read_csv(src/'history.csv').set_index('step',verify_integrity=True)
    index = pd.read_csv(src/'archive_index.csv')
    assert len(hist)==201 and len(index)==8442
    expected = {(s,m) for s in hist.index for m in a.NAMES}
    assert set(zip(index.step,index.matrix))==expected
    archive = src/'archived_spectra.npz'
    assert a.sha(archive)=="63ad6bd85e765b4ac0f8c0c4e0cac6390a82c3f2a7f3f7113556df213f061b17"
    jobs=[]
    with np.load(archive,allow_pickle=False) as data:
        for i in index.itertuples():
            x=data[i.key]
            assert a.esfingerprint(x)==i.sha256 and np.all(np.diff(x)<=0) and x.max()>0
            jobs.append((i.step,i.matrix,(i.rows,i.cols),x))
    jobs.sort(key=lambda j:j[0] not in (42542,43452,45500))
    rows=[]
    with ProcessPoolExecutor(max_workers=min(8,len(os.sched_getaffinity(0)))) as pool:
        for n,batch in enumerate(pool.map(replay,jobs,chunksize=3),1):
            rows.extend(batch)
            if n==126 or n%500==0:
                print(n,'spectra processed',flush=True)
                pd.DataFrame(rows).to_csv(out/'partial.csv',index=False)
    df=pd.DataFrame(rows).sort_values(['step','matrix','method'])
    assert len(df)==8442*len(a.METHODS) and not df.duplicated(['step','matrix','method']).any()
    df['valid']=df.fit_status.eq('ok') & np.isfinite(df.alpha)
    df['eligible']=df.valid & df.test_status.eq('ok')
    df['matched']=df.method.isin(methods) & (df.eligible & df.method.isin(methods)).groupby([df.step,df.matrix]).transform('sum').eq(3)
    df.join(hist,on='step',rsuffix='_training').to_csv(out/'fits.csv.gz',index=False)
    (out/'partial.csv').unlink(missing_ok=True)
    hist.to_csv(out/'history.csv')
    df.groupby(['step','role','method','fit_status','test_status'],dropna=False).size().to_csv(out/'coverage.csv')
    assert df.groupby('method').valid.sum().min()>0, 'Entire method missing'
    minima={c:hist.loc[hist.index>0,c].idxmin() for c in ['train_full_ppl','validation_ppl','test_ppl']}
    groups=pd.concat([df,df.assign(role='all'),df[df.role.isin(['Q','K'])].assign(role='QK')],ignore_index=True)
    parts=[]
    for field in ['valid','eligible','matched']:
        g=groups[groups[field]].groupby(['step','role','method'])
        parts.append(g[metrics].median().join(g.size().rename('count')).reset_index().assign(scope=field))
    summary=pd.concat(parts).merge(hist,left_on='step',right_index=True)
    summary.to_csv(out/'medians.csv',index=False)
    for data,label in [(summary,'summary'),(df,'layers')]:
        pd.concat([data[data.step==s].assign(minimum=c,perplexity=hist.at[s,c]) for c,s in minima.items()]).to_csv(out/('minima_'+label+'.csv'),index=False)
    print(summary[(summary.scope=='valid') & summary.role.isin(['K','Q']) & summary.step.isin(minima.values())][['step','role','method','alpha','count']].to_string(index=False))
    with PdfPages(out/'trajectories.pdf') as pdf:
        for role in a.ROLES:
            sub=df[df.role==role].copy()
            for field in ['alpha','ks','energy_keep','erg_gap_old','erg_gap_new']:
                fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True,layout='constrained')
                for b,ax in enumerate(axes.flat):
                    for m in methods:
                        d=sub[(sub.block==b)&(sub.method==m)]
                        ax.plot(d.step,d[field].where(d.valid),label=m,lw=1.2)
                    for s in minima.values():
                        ax.axvline(s,color='grey',lw=.6,ls=':')
                    if field=='alpha':
                        ax.axhline(2,color='black',ls='--',lw=.7)
                    ax.set_title(f'Block {b}')
                    ax.grid(alpha=.15)
                axes[0,0].legend(fontsize=8)
                fig.suptitle(f'WikiText-103 Modern-29M | {role} | {field} vs training step\nDotted lines from left: test, validation and training minima. Silverstein estimates population alpha.')
                pdf.savefig(fig)
                plt.close(fig)
    print('Verified',len(df),'fit records',minima)

if __name__=='__main__':
    analyze()
