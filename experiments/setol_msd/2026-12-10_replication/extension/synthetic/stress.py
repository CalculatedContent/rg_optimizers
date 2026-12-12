"""Exploratory sensitivity to three alternative definitions of a white background."""
from lower_bulk import *
def test(z):
    M,N,k,kind=z
    rng=np.random.default_rng([153016,M,N,k,['gapless','ambient_n','replaced'].index(kind)])
    rows=[];inputs=[]
    for i in range(50):
        g=M-k if kind!='replaced' else M
        n=round(g*N/M) if kind=='gapless' else N
        G=rng.normal(size=(g,n))/np.sqrt(n)
        bulk=np.linalg.eigvalsh(G@G.T)[:M-k]
        y=np.sort(np.r_[bulk,bulk[-1]/rng.random(k)])[::-1]
        inputs.append(y)
        rank,dist,d0=mp_onset(y,M/N)
        rows.append(dict(M=M,N=N,family=kind,truth=2.,planted=k,rep=i,k_MP=rank,KS=dist,full_KS=d0))
    t=pd.DataFrame(rows);x=np.stack(inputs)
    t['k_WW']=ww(x)['k_clip'] if M==128 else scan(x)[2]
    for n in ['WW','MP']:
        t['error_'+n]=(t['k_'+n]-k).abs()
        t['bias_'+n]=t['k_'+n]-k
    return t
if __name__=='__main__':
    tasks=[(m,n,round(m*k/128),f) for m,n in [(128,128),(300,784)] for k in [10,30,60] for f in ['gapless','ambient_n','replaced']]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:d=pd.concat(pool.map(test,tasks),ignore_index=True)
    d.to_csv(HERE/'stress_trials.csv.gz',index=False)
    tab=d.groupby(['family','M','N']).agg(draws=('KS','size'),WW_MAE=('error_WW','mean'),MP_MAE=('error_MP','mean'),WW_bias=('bias_WW','mean'),MP_bias=('bias_MP','mean'),median_KS=('KS','median'),median_full_KS=('full_KS','median'))
    tab.to_csv(HERE/'stress.csv');print(tab.to_string())
