"""Evaluate all solutions, plus simple no-Pareto references, on the exact sample."""
from controls import *
from scipy.optimize import minimize_scalar
names=['Center','α − 0.5','α + 0.5','Fraction ÷ 2','Fraction × 2','Scale ÷ 1.25','Scale × 1.25','Ratio × 1.25']
rec={q:json.load(open(OUT/(q+'.json'))) for q in ('AA','BB','AB','BA')}
def smooth(r,grid):
    f,a,mu,t=(r[k] for k in ['population_fraction','alpha','population_scale','population_onset_ratio'])
    tau=np.r_[1.,t*np.exp(ss._LOG_QUANTILES/(a-1))]
    z,F,valid=ss._forward(tau,np.r_[1-f,f*ss._MASSES],1.,np,refine_bulk=True,bulk_points=2048)
    assert valid
    return np.interp(grid/mu,z,F,left=0,right=1)
def cost(F):return np.sum(np.sqrt(1+(4*(F-(np.arange(len(x))+.5)/len(x)))**2)-1)
def ks(F):return np.max(abs(F-(np.arange(len(F))+.5)/len(F)))+.5/len(F)
def scores(F):
    return dict(cost=cost(F),ks_full=ks(F),ks13=ss._conditional_ks(F[-14:]),ks14=ss._conditional_ks(F[-15:]),predicted_above_max=128*(1-F[-1]))
def two(p,grid):
    a,b,f=p
    z,F,v=ss._forward(np.array([a,b]),np.array([1-f,f]),1.,np,refine_bulk=True,bulk_points=2048)
    assert v
    return np.interp(grid,z,F,left=0,right=1)
def main():
    grid=np.unique(np.r_[x,np.geomspace(x.min(),45,1200)])
    fields={'lambda':grid}
    rows=[];steps=[]
    for q,o in rec.items():
        assert len(o['starts'])==8 and o['winner']==2 and o['digest']==sha
        for i,row in enumerate(o['starts']):
            f=row['fit'];name=q+str(i+1)
            assert f['converged'] and f['k']>=2
            fields[name]=smooth(f,grid)
            fields[name+'_fit']=np.interp(grid,f['cdf_x'],f['cdf'],left=0,right=1)
            V=fields[name][np.searchsorted(grid,x)]
            C=fields[name+'_fit'][np.searchsorted(grid,x)]
            assert abs(f['tail_ks']-ss._conditional_ks(V[-14:]))<1e-9
            assert abs(f['cost']-cost(C))<1e-9
            out=dict(run=q,no=i+1,choice=names[i],winner=i==o['winner'],nfev=row['nfev'],stop=row['stop'],optimality=row['optimality'],
                    ks13_fitgrid=ss._conditional_ks(C[-14:]),**{k:v for k,v in f.items() if k not in ['cdf_x','cdf']})
            out.update({'dense_'+k:v for k,v in scores(V).items()})
            rows.append(out)
            for j,(a,p,ls0,lr,c,n) in enumerate(row['path']):
                steps.append(dict(run=q,no=i+1,iteration=j+1,nfev=n,alpha=a,fraction=p,scale=np.exp(ls0)*np.median(x),ratio=np.exp(lr),cost=c))
    pd.DataFrame(rows).to_csv(OUT/'solutions.csv',index=False)
    pd.DataFrame(steps).to_csv(OUT/'paths.csv',index=False)
    # Bulk-only reference with identical soft-L1 cost.
    mu=minimize_scalar(lambda t:cost(mp(x/t)),bounds=(4,11),method='bounded',options={'xatol':1.e-10}).x
    fields['mp']=mp(grid/mu)
    # Two point masses as the alpha -> infinity limit, with ordered scales.
    def params(theta):
        a,r,f=theta
        return a,a*r,f
    models=[]
    for q in [[.41,19.9,.94],[.45,18,.94],[1.,8.,.95],[7.,1.5,.05]]:
        z=ls(lambda u:4*(two(params(u),x)-(np.arange(128)+.5)/128),q,
             loss='soft_l1',bounds=([1.e-5,1,.001],[x[-1]*2,20,.999]),ftol=1e-9,diff_step=3.e-4)
        if z.success:models.append(z)
    a,b,f=params(min(models,key=lambda r:r.cost).x)
    fields['two']=two((a,b,f),grid)
    refs=[];stat=[]
    for name in ['AA3','BB3','mp','two']:
        F=fields[name][np.searchsorted(grid,x)]
        refs.append(dict(model=name,**scores(F)))
        for h in range(3,65):
            stat.append(dict(model=name,h=h,threshold=x[-h-1],ks=ss._conditional_ks(F[-h-1:]),hill=hill(x,h)))
    print('MP scale',mu,'two scales',a,b,'fraction',f)
    print(pd.DataFrame(refs).to_string(index=False))
    pd.DataFrame(refs).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(stat).to_csv(OUT/'windows.csv',index=False)
    (OUT/'parameters.json').write_text(json.dumps(dict(mp_scale=mu,small=a,large=b,large_fraction=f)))
    np.savez_compressed(OUT/'curves.npz',**fields)
    np.savetxt(OUT/'spectrum.csv',x,header='eigenvalue',comments='')
if __name__=='__main__':main()
