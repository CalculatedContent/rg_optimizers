"""Independently compare the GitHub Actions calculations, checkpoint IDs and predicted labels."""
import numpy as np, pandas as pd
from pathlib import Path
import hashlib, json
root=Path(__file__).resolve().parent
def read(p):return pd.read_csv(root/(p+'.csv'))
def compare():
    s=read('multiseed/ranks').rename(columns={'name':'layer','gap':'gap_ww'})
    m=read('mnist/results/spectra')
    native=read('github/msd-native-verification/native')
    nsets=[]
    for task,d,keys in [('mnist',m,['seed','lr','layer']),('shakespeare',s,['seed','layer'])]:
        z=native[native.task==task].merge(d[keys+['k_ww','k_erg','gap_ww','a4','alpha_ww']],on=keys,validate='one_to_one')
        assert len(z)==len(d)
        for a,b in [('alpha','alpha_ww'),('msd_alpha4','a4'),('num_pl_spikes','k_ww'),('num_ERG_spikes','k_erg'),('ERG_gap','gap_ww')]:
            z['diff_'+a]=z[a]-z[b]
        nsets.append(z)
    f=pd.concat(nsets).sort_values(['task','lr','seed','layer'])
    assert len(f)==180
    print(f.groupby('task')[[p for p in f.columns if p.startswith('diff_')]].agg(lambda x:x.abs().max()).T)
    assert f[['diff_num_pl_spikes','diff_num_ERG_spikes','diff_ERG_gap']].abs().to_numpy().max()==0
    assert f[['diff_alpha','diff_msd_alpha4']].abs().to_numpy().max()<1e-7
    print('Rank differences',sum((f.diff_num_pl_spikes!=0)|(f.diff_num_ERG_spikes!=0)|(f.diff_ERG_gap!=0)))
    f.to_csv(root/'layer_crosscheck.csv',index=False)
    labels=read('mnist/results/metrics')
    t=read('github/msd-native-verification/torch_metrics').merge(labels,on=['lr','seed','epoch','case','split'],suffixes=('_torch','_numpy'),validate='one_to_one')
    assert len(t)==180
    for a in ['r1','r2','baseline_correct','correct','changed','ce']:
        t['diff_'+a]=t[a+'_torch']-t[a+'_numpy']
    print(t.filter(regex='^diff_').abs().max())
    bad=t[t.filter(regex='^diff_').drop(columns=['diff_ce']).abs().sum(axis=1)>0]
    print('Count or rank disagreements',len(bad))
    if len(bad): print(bad[['seed','lr','case','split','diff_baseline_correct','diff_correct','diff_changed']].head(10))
    assert len(bad)==0 and t.diff_ce.abs().max()<2e-6
    t.to_csv(root/'functional_crosscheck.csv',index=False)
    tested=0
    for (lr,seed),g in labels.groupby(['lr','seed']):
        prefix='LR_'+str(int(round(lr*100)))
        pred=root/'mnist'/'results'/(prefix+'_seed_'+str(seed))/'predictions.npz'
        p=dict(np.load(pred))
        ids={'validation':p['validation'],'test':np.arange(60000,70000),'train':np.setdiff1d(np.arange(60000),p['validation'])}
        for row in g.itertuples():
            i=ids[row.split]
            assert len(i)==row.n and np.sum(p[row.case][i]==p['truth'][i])==row.correct
            assert np.sum(p[row.case][i]!=p['full'][i])==row.changed
            assert row.correct-row.baseline_correct==row.gained-row.lost==row.difference
            tested+=1
    print('MNIST rows checked against predictions',tested)
    for folder,path in [('multiseed','multiseed/seed_{}/predictions.npz'),('early','early/pred_{}.npz')]:
        data=read(folder+'/metrics').query("status=='ok'")
        checks=read(folder+'/checks')
        if folder=='early': data['case']=data.group+'_'+data.rule
        for seed,g in data.groupby('seed'):
            p=dict(np.load(root/path.format(seed)))
            for row in g.itertuples():
                assert np.sum(p[row.case]!=p['baseline_full'])==row.different_top1
                assert np.sum(p[row.case]==p['truth'])==row.correct
            src=root/'github'/'sgdm-five'/('seed_'+str(seed))
            for label in ['initial','early','final']:
                j=json.loads((src/'checks.json').read_text())[label]
                assert abs(j['loss']-j['recorded'])<1e-5
                assert max(map(abs,j['relative_errors'].values()))<1e-4
            if folder=='multiseed':
                assert hashlib.sha256((src/'final.npz').read_bytes()).hexdigest()==checks.set_index('seed').loc[seed,'sha256']
        print(folder,'prediction checks',len(data))
if __name__=='__main__':compare()

