"""Independent NumPy sweep over every shape and scale on Muon L1 K."""
from report_windows import *
def score_all(p,k):
    n=p.shape[-1]
    def one(h):
        if h<2 or h>=n:return np.full(len(p),np.inf)
        b=p[:,-h-1,None];s=1-b
        return np.where(s[:,0]>1.e-12,ad((p[:,-h:]-b)/np.maximum(s,1.e-12)),np.inf)
    t3,t4,t5,r=sizes(n,k)
    a=ad(p)
    v=np.stack([one(j) for j in (t3,t4,t5)],axis=1)
    b=one(r)
    return np.column_stack([a,a[:,None]+v,a+v.mean(axis=1),a+b,a+one(r-1),np.where(np.isfinite(b),a,np.inf)])
def verify():
    raw=np.load(HERE/'1.0.npz')
    j=int(np.flatnonzero(raw['labels']=='K1')[0])
    x=run.inputs('test')['K1']
    best=raw['loss'][:,j].copy()
    best[best>1e45]=np.inf
    delta=0.;ties=0
    for b,i in enumerate(panel.IDS):
        z,F=knots('bank',i)
        scales=np.median(x)/np.interp(.5,F,z)*np.exp(panel.OFF)
        p=np.interp(x[None,:]/scales[:,None],z,F,left=0,right=1)
        vals=score_all(p,MODELS[i][1])
        expected=vals.min(axis=0)
        selected=vals[raw['step'][b,j],np.arange(len(RULES))]
        assert np.allclose(best[b],expected,atol=1.e-9,rtol=2.e-6)
        assert np.allclose(selected,expected,atol=1.e-9,rtol=2.e-6)
        ties+=((raw['step'][b,j]!=vals.argmin(axis=0))&np.isfinite(expected)).sum()
        mask=np.isfinite(expected)
        if mask.any():delta=max(delta,abs(best[b,mask]-expected[mask]).max())
    print('Verified Muon K1:',len(panel.IDS)*len(panel.OFF),'shapes and scales,',len(RULES),'losses, max error',delta,'tied scales',ties)
    for n in (10,64,65,128,384,1280,4096):
        p=np.linspace(.01,.99,n)
        for r in (0,1,2,3,n-1,n):
            scores=score_all(p[None,:],r)[0]
            assert np.isfinite(scores[5])==(2<=r<n)
            assert np.isfinite(scores[6])==(3<=r<=n)
            assert np.isfinite(scores[7])==(2<=r<n)
    print('Strict exceedance support passed at both ends')
if __name__=='__main__':verify()
