"""Test the dependence of checkpoint rankings on which validation windows were scored."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def analyze(c,m,r):
    out=[]
    # Paired reweighting of 16 disjoint validation windows, never resampling checkpoints.
    w=np.random.default_rng(20261223).multinomial(16,np.ones(16)/16,size=2048)
    w=np.vstack([np.ones(16),w])
    for name,ck in c.groupby('model',sort=False):
        ck=ck.sort_values('step')
        assert ck.target_sha.nunique()==1
        nll=np.array(ck.nll.map(json.loads).to_list())
        loss=(w@nll.T)/16384
        np.testing.assert_allclose(loss[0],ck.loss,atol=1e-12,rtol=1e-12)
        assert (np.diff(np.sort(loss,axis=1),axis=1)>0).all()
        mr=m.loc[m.model==name].pivot(index='step',columns=['estimator','scope','method'],values='mean_alpha').reindex(ck.step)
        for col in mr:
            x=mr[col]
            mask=x.notna().to_numpy()
            if mask.sum()<5 or x.nunique()<2:continue
            b=x.dropna().rank().to_numpy()
            a=loss[:,mask].argsort(axis=1).argsort(axis=1)+1
            b=b-b.mean()
            a=a-a.mean(1,keepdims=True)
            vals=a@b/(np.linalg.norm(b)*np.linalg.norm(a[0]))
            low,med,high=np.quantile(vals[1:],[.025,.5,.975])
            out.append((name,*col,mask.sum(),vals[0],low,med,high,(vals[1:]>0).mean()))
    keys=['model','estimator','scope','method']
    df=pd.DataFrame(out,columns=keys+['n','rho','rho_p025','rho_p50','rho_p975','share_positive'])
    tmp=r.dropna(subset=['rho']).merge(df,on=keys,validate='one_to_one')
    assert len(tmp)==r.rho.notna().sum()==len(df)
    np.testing.assert_allclose(tmp.rho_x,tmp.rho_y,atol=1e-12)
    return df

if __name__=='__main__':
    path=Path(sys.argv[1])
    m=pd.read_csv(path/'means.csv')
    df=analyze(pd.read_csv(path/'checkpoints.csv'),m,pd.read_csv(path/'correlations.csv'))
    df.to_csv(path/'paired_windows.csv',index=False)
    print(len(df),'independently verified rank correlations')
