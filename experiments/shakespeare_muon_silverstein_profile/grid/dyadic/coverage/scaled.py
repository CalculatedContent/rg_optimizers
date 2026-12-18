"""Sensitivity study on 128 paired controls and eight Muon K/Q probes."""
from report_windows import *
import search_windows as sw
def main():
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd',
                    '-shared','-fPIC',str(HERE/'scaled.cpp'),'-o',str(HERE/'scaled.so')],check=True)
    dll=ct.CDLL(str(HERE/'scaled.so')).scaled
    dll.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    dll.restype=None
    sim=run.simulation()
    data=run.inputs('test')
    data={k:data[k] for k in ['K0','K1','K2','K3','Q0','Q1','Q2','Q3']}
    data.update({label:pair[0] for label,pair in sim.items()})
    x=np.asarray(list(data.values()))
    m,n=x.shape
    med=np.median(x,axis=1)
    assert n==128 and m==136
    models=[int(i) for i in panel.IDS if MODELS[i][0]>1 and MODELS[i][1]>=2]
    loss=np.empty((len(models),m,3)); step=np.zeros(loss.shape,dtype='uint8')
    for j,i in enumerate(models):
        z,F=knots('bank',i)
        s=med[:,None]/np.interp(.5,F,z)*np.exp(panel.OFF)
        h=sizes(n,MODELS[i][1])
        dll(m,n,len(panel.OFF),len(z),x.ctypes.data,s.ctypes.data,z.ctypes.data,F.ctypes.data,
            h.ctypes.data,loss[j].ctypes.data,step[j].ctypes.data)
    orig=pd.read_csv(OUT/'silver_controls.csv.gz').query("rule=='all_k'").set_index('label')
    orig2=pd.read_csv(OUT/'all_k.csv.gz').set_index('label')
    output=[]
    for j,name in enumerate(data):
        for d,rule in enumerate(['all_k','scaled_k','scaled_above']):
            v=loss[:,j,d]
            i=v.argmin()
            a,k,r=MODELS[models[i]]
            z,F=knots('bank',models[i])
            sc=med[j]/np.interp(.5,F,z)*np.exp(panel.OFF[step[i,j,d]])
            h=k-int(d==2)
            p=np.interp(x[j]/sc,z,F,left=0,right=1)
            objective=ad(p)+strict(p,h)*(h/n if d else 1)
            assert np.isfinite(objective) and np.isclose(objective,v[i],atol=2.e-8,rtol=1.e-5)
            if d==0:
                row=(orig if name in sim else orig2).loc[name]
                assert np.allclose([a,k,r*sc],[row.alpha,row['rank'],row.onset])
            rec=dict(label=name,rule=rule,alpha=a,rank=k,onset=r*sc,score=objective,full_AD=ad(p),full_KS=ks(p))
            if name in sim:
                suite,kind,_=name.split(':')
                ta,tk,to=TRUTHS[kind]
                y=np.interp(sim[name][1]/sc,z,F,left=0,right=1)
                rec.update(suite=suite,kind=kind,true_k=tk,true_alpha=ta if ta>1 else None,
                           true_onset=to if ta>1 else None,test_KS=ks(y),test_AD=ad(y))
            output.append(rec)
    df=pd.DataFrame(output)
    write('scaled.csv',df)
    p=df[df.true_alpha.notna()].copy()
    p['k_ae']=abs(p['rank']-p.true_k)
    p['a_ae']=abs(p.alpha-p.true_alpha)
    p['onset_pct']=100*abs(p.onset/p.true_onset-1)
    p['high']=p['rank']>=64
    q=pd.concat([p,p.assign(kind='all'),p.assign(kind='all',suite='both')]).groupby(['suite','kind','rule'])
    out=q.agg(n=('label','size'),rank_MAE=('k_ae','mean'),alpha_MAE=('a_ae','mean'),high=('high','sum'),
              mean_pct=('onset_pct','mean'),median_pct=('onset_pct','median'),held_KS=('test_KS','mean')).reset_index()
    write('scaled_summary.csv',out)
    print(out[out.suite=='both'].to_string(index=False))
if __name__=='__main__':main()
