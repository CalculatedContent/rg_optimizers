"""Open-Sci 130M analysis. Run with Python 3.12, pandas, scipy and numpy.
Pass the checked-out opensci_seven/results directory as argument or set DATA.
"""
from pathlib import Path
import sys,os,math,hashlib,itertools
import numpy as np,pandas as pd
from scipy.stats import spearmanr,pearsonr
root=Path(os.getenv("DATA", Path(__file__).resolve().parent.parent/"results"))
if __name__=='__main__' and len(sys.argv)>1:root=Path(sys.argv[1])
out=Path('tables');out.mkdir(exist_ok=True)
manifest={k:v for v,k in [l.split(maxsplit=1) for l in (root/'SHA256SUMS').read_text().splitlines()]}
def read(name):
    p=root/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[name],name
    return pd.read_csv(p)
S=read('summary.csv').sort_values('release_ppl').set_index('dataset')
T=read('scores.csv')
datasets=S.index.tolist()
X=pd.concat([read(f'{r.slug}/matrices.csv.gz').assign(dataset=n) for n,r in S.iterrows()],ignore_index=True)
X['t']=X.step.fillna(72661).astype(int)
X.rename(columns={'ww_estimator':'estimator','ww_block':'block','ww_role':'role'},inplace=True)
assert len(X)==284*155*2 and len(T)==284 and len(set(T.tensor_sha256))==284
assert not X.duplicated(['dataset','tag','block','role','estimator']).any()
assert X.groupby(['dataset','tag','estimator']).size().eq(155).all()
assert X.fit_ok.eq(X.status.eq('success')&np.isfinite(X.alpha)&X.alpha.gt(1)).all()
assert X.groupby(['dataset','t','block','role']).gram_effective_rank.nunique().eq(1).all()
assert np.allclose(np.exp(T.test_loss),T.test_ppl,rtol=1e-12)
A='Slope-MP';B='MLE'
steps=list(range(28000,72001,2000));release=72661
roles=['Q','K','V','O','gate','up','down','token_embedding','K+Q','projections','all']
def extract():
    groups=[]
    for name in roles:
        if name=='all':part=X
        elif name=='projections':part=X[X.block>=0]
        else:part=X[X.role.isin(name.split('+'))]
        part=part.copy()
        part['weighted']=part.gram_effective_rank*part.alpha.where(part.fit_ok)
        part['weight']=part.gram_effective_rank.where(part.fit_ok)
        part['value']=part.alpha.where(part.fit_ok)
        part['fixed_weight']=part.weight.where(part.constant)
        part['fixed_product']=part.weighted.where(part.constant)
        g=part.groupby(['dataset','t','estimator']).agg(ppl=('test_ppl','first'),mean=('value','mean'),sd=('value','std'),q25=('value',lambda a:a.quantile(.25)),q75=('value',lambda a:a.quantile(.75)),valid=('value','count'),expected=('role','size'),mass=('weight','sum'),weighted=('weighted','sum'),rank_mean=('gram_effective_rank','mean'),traps=('num_traps','sum'),fixed_mass=('fixed_weight','sum'),fx=('fixed_product','sum'))
        g['alpha']=g.weighted/g.mass
        g['fixed_alpha']=g.fx/g.fixed_mass
        g['scope']=name
        groups.append(g.drop(columns=['weighted','fx']).reset_index())
    M=pd.concat(groups,ignore_index=True).rename(columns={'t':'step'})
    M['release']=M.step.eq(release)
    M['common']=M.step.isin(steps)
    M['loss']=np.log(M.ppl)
    M.to_csv(out/'trajectory.csv',index=False)
    return M
if __name__=='__main__' or not (out/'trajectory.csv').exists():M=extract()
else:M=pd.read_csv(out/'trajectory.csv')
def array(role='Q',est=A,col='alpha'):
    return M[(M.estimator==est)&M.scope.eq(role)].pivot(index='step',columns='dataset',values=col).reindex(columns=datasets)
ppl=array(col='ppl');loss=np.log(ppl)
def rho(a,b):
    a=np.asarray(a);b=np.asarray(b);mask=np.isfinite(a)&np.isfinite(b)
    return spearmanr(a[mask],b[mask]).statistic if mask.sum()>2 and len(set(a[mask]))>1 and len(set(b[mask]))>1 else np.nan
def paircorr(a,b):return np.corrcoef(np.ravel(a),np.ravel(b))[0,1]
def twoway(x):return x-x.mean()-x.mean(axis=1).to_numpy()[:,None]+np.mean(x.to_numpy())
def profiles(t=release,role="Q",est=A,col="alpha"):
    m=X[(X.role==role)&(X.estimator==est)&(X.t==t)]
    return m.pivot(index='block',columns='dataset',values=col).reindex(columns=datasets)
def getstats():
    windows={'common':(28000,72000),'flat':(28000,58000),'cool':(60000,72000),'pre14':(44000,58000),'late14':(58000,72000)}
    rows=[];across=[]
    for est in [A,B]:
        for role in roles:
            x=array(role,est);arith=array(role,est,'mean');fx=array(role,est,'fixed_alpha')
            for d in datasets:
                for win,(start,end) in windows.items():
                    cut=x.loc[start:end,d];ll=loss.loc[start:end,d]
                    rows.append(dict(dataset=d,scope=role,estimator=est,period=win,start=start,end=end,n=cut.count(),
                        alpha_start=cut.iloc[0],alpha_end=cut.iloc[-1],change=cut.iloc[-1]-cut.iloc[0],
                        loss_change=ll.iloc[-1]-ll.iloc[0],ppl_percent=100*np.expm1(ll.iloc[-1]-ll.iloc[0]),
                        rho=rho(cut,ll),mean_rho=rho(arith.loc[start:end,d],ll),fixed_rho=rho(fx.loc[start:end,d],ll),delta_rho=rho(cut.diff(),ll.diff()),
                        slope_per_2k=np.polyfit(np.arange(len(cut)),cut,1)[0],decreases=(cut.diff()<0).sum()))
            for t in steps+[release]:
                across.append(dict(t=t,scope=role,estimator=est,rho=rho(x.loc[t],loss.loc[t]),r=paircorr(x.loc[t],loss.loc[t]),rho_arithmetic=rho(arith.loc[t],loss.loc[t]),rho_excluding_commoncorpus=rho(x.loc[t].iloc[:-1],loss.loc[t].iloc[:-1]),rho_004=rho(x.loc[t].drop(['DCLM','C4']),loss.loc[t].drop(['DCLM','C4']))))
    W=pd.DataFrame(rows);W.to_csv(out/'within_run.csv',index=False)
    C=pd.DataFrame(across);C.to_csv(out/'across_runs.csv',index=False)
    return W,C
def decompose():
    rows=[]
    for est in [A,B]:
        for role in ['Q','K']:
            for start,end in [(44000,58000),(58000,72000),(60000,72000)]:
                f1=profiles(start,role,est);f2=profiles(end,role,est)
                r1=profiles(start,role,est,'gram_effective_rank');r2=profiles(end,role,est,'gram_effective_rank')
                w1=r1/r1.sum();w2=r2/r2.sum()
                for d in datasets:
                    delta=f2[d]-f1[d]
                    dr=r2[d]-r1[d]
                    rows.append(dict(dataset=d,estimator=est,role=role,start=start,end=end,falling=int((delta<0).sum()),rank_falling=int((dr<0).sum()),arithmetic_change=delta.mean(),weighted_change=(f2[d]*w2[d]-f1[d]*w1[d]).sum(),via_fits=(((w1[d]+w2[d])/2)*delta).sum(),via_weights=(((f1[d]+f2[d])/2)*(w2[d]-w1[d])).sum(),mean_rank_change=dr.mean()))
    D=pd.DataFrame(rows)
    assert np.allclose(D.via_fits+D.via_weights,D.weighted_change)
    D.to_csv(out/'layer_changes.csv',index=False)
    X[(X.role.isin(['Q','K']))&(X.t.isin([44000,58000,60000,72000,72661]))].to_csv(out/'layer_snapshots.csv',index=False)
    return D
if __name__=='__main__':
    W,C=getstats();D=decompose()
    print('weighted mean Q across eight')
    print(pd.DataFrame({'PPL':ppl.mean(axis=1),'Q':array().mean(axis=1),'K':array('K').mean(axis=1),'Q MLE':array('Q',B).mean(axis=1),'rQ':array(col='rank_mean').mean(axis=1),'rK':array('K',col='rank_mean').mean(axis=1),'all':array('all').mean(axis=1),'loss':loss.mean(axis=1)}).loc[28000:].round(4))
