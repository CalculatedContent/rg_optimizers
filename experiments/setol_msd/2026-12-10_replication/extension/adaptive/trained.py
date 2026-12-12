"""Apply the synthetic rank search to frozen real ESDs. Never read labels."""
from adaptive import *
def test():
    rows=[]
    root=HERE.parent
    for p in sorted((root/'runs').glob('*/ranks.csv')):
        x=dict(np.load(p.parent/'esd.npz'))
        for r in pd.read_csv(p).itertuples():
            n=512 if r.role in ['in','out'] else 128
            rows.append(dict(tag=r.tag,seed=r.seed,name=r.name,k_WW=r.ww,k_ERG=r.erg,near=r.near,a4=r.a4,**fit(x[r.name],n)))
    df=pd.read_csv(root.parent/'mnist/results/spectra.csv')
    for r in df.itertuples():
        x=np.load(root.parent/'mnist/results'/f'LR_{round(r.lr*100)}_seed_{r.seed}'/'eigenvalues.npz')[r.layer]
        rows.append(dict(tag='MNIST_'+r.layer,seed=r.seed,lr=r.lr,name=r.layer,k_WW=r.k_ww,k_ERG=r.k_erg,near=r.near,a4=r.a4,**fit(x,r.N)))
    t=pd.DataFrame(rows)
    for k in ['joint','WW','lower','fixed']:
        t[k+'_abs_gap']=(t['k_'+k]-t.k_ERG).abs()
    t.to_csv(HERE/'trained.csv',index=False)
    d=t.groupby(['tag','near']).agg(n=('a4','size'),k_WW=('k_WW','median'),k_erg=('k_ERG','median'),k_joint=('k_joint','median'),k_lower=('k_lower','median'),lower_gap=('lower_abs_gap','median'),lower_span=('lower_span','median'),WW_gap=('WW_abs_gap','median'),joint_gap=('joint_abs_gap','median'),span=('span','median'),mismatch=('mismatch','sum'),D_B=('bulk_ks','median'),D_T=('tail_ks','median'),median_cost=('cost','median'))
    d.to_csv(HERE/'trained_summary.csv')
    print(d.round(3).to_string())
    print(t.groupby(['tag','low_family']).size())
if __name__=='__main__':test()
