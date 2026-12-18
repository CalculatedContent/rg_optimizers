"""Re-estimate the empirical examples from Figures 1 and 8 on original inputs."""
import sys
from pathlib import Path
from run import check_code, pl, mp, ss, ww_reference, np, pd
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
check_code()
xdata=pd.read_csv(here/'illustration_inputs.csv',float_precision='round_trip')
rows=[];curves={}
for name,g in xdata.groupby('layer',sort=False):
    x=g.eigenvalue.to_numpy()
    shape=(100,300) if name=='MNIST FC2' else (128,128)
    assert len(x)==shape[0] and np.all(np.diff(x)<0)
    ordinary=pl.WWFit(x)
    limited=ww_reference(x)
    if name=='Shakespeare Q':
        m,t,k=ordinary.alpha,ordinary.xmin,len(ordinary.data)
    else:
        m,k=limited['alpha'],limited['k']
        t=x[k-1]
    s=mp.fit_sharp_mp(x,shape)
    edge=s['bulk_mean']*(1+np.sqrt(s['q']))**2
    u=max(edge,s['tail_onset'])
    j=int((x>=u).sum())
    row=dict(layer=name,mle=m,t=t,k=k,alpha=s['alpha'],scale=s['bulk_mean'],
             q=s['q'],p=s['tail_weight'],onset=s['tail_onset'],edge=edge,u=u,n=j,
             keep=len(s['posterior_indices']),
             conditional_mle=1+j/np.log(x[:j]/x[j-1]).sum() if j>=2 else None)
    try:
        z=ss.fit_silverstein(x,shape)
        assert np.isclose(z['init_raw'],s['alpha'])
        row.update(seed=z['init_raw'],alpha_H=z['alpha'],pop_t=z['population_onset'],
                   emp_t=z['empirical_cutoff'],proxy=z['k'],ks=z['tail_ks'])
        curves[name+'_x']=z['cdf_x']
        curves[name+'_F']=z['cdf']
    except ValueError as exc:
        row['error']=str(exc)
    rows.append(row)
d=pd.DataFrame(rows).set_index('layer')
d.to_csv(out/'illustrations.csv')
np.savez_compressed(out/'curves.npz',**curves)
a=pd.read_csv(here/'illustration_reference.csv',index_col='layer',float_precision='round_trip')
assert len(a)==len(d)==3
delta=d.reindex_like(a)-a
delta.to_csv(out/'illustration_deltas.csv')
print(d.round(5).to_string(),flush=True)
print('Largest change from earlier 0.9.3 illustration replay',delta.abs().max().max())
