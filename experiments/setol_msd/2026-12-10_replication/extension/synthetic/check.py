"""Cross-check independent cutoff implementations and the MP CDF."""
from lower_bulk import *
from scipy.integrate import quad
sys.path.insert(0,str(HERE.parent))
from cutoffs import decide
for c in [1.,300/784]:
    u,v=(1-np.sqrt(c))**2,(1+np.sqrt(c))**2
    for a in np.linspace(u+.001,v-.001,15):
        val=quad(lambda z:np.sqrt((z-u)*(v-z))/(2*np.pi*c*z),u,a,epsabs=1e-11)[0]
        assert abs(mp_cdf(a,c)-val)<1e-8
    m,n=(128,128) if c==1 else (300,784)
    rng=np.random.default_rng([34983,m])
    x=np.stack([np.linalg.svd(rng.normal(size=(m,n))/np.sqrt(n),compute_uv=False)**2 for _ in range(15)])
    for j in [0,2,5]:
        rr,aa=scan_all(x[:,j:],j)
        for i,y in enumerate(x):
            ref=decide(y,j)
            for z,name in enumerate(METHODS):
                assert rr[i,z]==ref[name.lower()]
                assert abs(aa[i,z]-ref['alpha_'+name.lower()])<1e-10
for f,t in [('trials',3600),('lower_bulk_trials',1900),('stress_trials',900)]:
    d=pd.read_csv(HERE/(f+'.csv.gz'))
    assert len(d)==t and not d.duplicated(['M','family','truth','planted','rep']).any()
print('All 6,400 synthetic cases present. MP CDF and 450 rank / slope pairs cross-checked.')
