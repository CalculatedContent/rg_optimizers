"""Verify forecasts, matched budgets, source metrics and every calibrated decision."""
from transfer import *
from msd_diagnostic import body,compress_qk
def cross():
    records=[]
    for t in TAGS:
        for s in range(1340,1345):
            local=BASE/'runs'/f'{t}_{s}'
            gh=BASE/'remote'/('cutoff-'+t)/'runs'/f'{t}_{s}'
            a=pd.read_csv(local/'metrics.csv');b=pd.read_csv(gh/'metrics.csv')
            assert len(a)==len(b)
            assert (a[['method','group','budget','changed','full_correct']]==b[['method','group','budget','changed','full_correct']]).all().all()
            first=a.iloc[0]
            archive_delta=archive_ce=np.nan
            if t!='sgdm':
                score=json.loads((srcpath(t,s)/'checks.json').read_text())['final']['test']
                assert abs(score['loss_nats_per_character']-first.full_ce)<1.e-6
                archive_delta=first.full_correct-round(score['next_character_accuracy']*first.targets)
                archive_ce=first.full_ce-score['loss_nats_per_character']
                if archive_delta: print('Recorded count discrepancy against archived PyTorch endpoint',t,s,archive_delta)
                assert (t,s,archive_delta)==('long',1341,-1) or archive_delta==0
            x,y=(dict(np.load(p/'predictions.npz')) for p in [local,gh])
            assert x.keys()==y.keys()
            total=sum(x[k].size for k in x)
            mismatches=sum(np.sum(x[k]!=y[k]) for k in x)
            assert mismatches==0
            r=pd.read_csv(local/'ranks.csv');gr=pd.read_csv(gh/'ranks.csv')
            assert (r[METHODS]==gr[METHODS]).all().all()
            records.append(dict(tag=t,seed=s,archive_delta=archive_delta,archive_ce=archive_ce,interventions=len(a),matrices=len(r),labels=total,
                 mismatches=mismatches,worst_KL_difference=(a.kl-b.kl).abs().max(),worst_alpha4_error=(r.a4-gr.a4).abs().max(),validation_error=first.val_error))
    df=pd.DataFrame(records);df.to_csv(BASE/'action_check.csv',index=False)
    print('GitHub control',df.sum(numeric_only=True).to_dict())
def audit():
    allrows=pd.read_csv(BASE/'adaptive'/'trained_guard.csv')
    for row in allrows.itertuples():
        if row.tag.startswith('MNIST'):
            m=784 if row.name=='FC1' else 300
            x=np.load(BASE.parent/'mnist'/'results'/f'LR_{round(row.lr*100)}_seed_{row.seed}'/'eigenvalues.npz')[row.name]
        else:
            m=512 if row.name.startswith(('in','out')) else 128
            x=np.load(BASE/'runs'/f'{row.tag}_{row.seed}'/'esd.npz')[row.name]
        d=body(x,m)
        assert (d['status']=='sharp-candidate')==row.eligible
        assert d.get('candidate',0)==row.k_lower
        if d['status']!='white-compatible':
            other=body(x*80,m)
            assert d['candidate']==other['candidate'] and d['status']==other['status']
    print('Rechecked all',len(allrows),'adaptive records')
    for tag in TAGS:
        for seed in range(1340,1345):
            dest=BASE/'runs'/f'{tag}_{seed}'
            y=dict(np.load(dest/'predictions.npz'))
            for f in ['metrics','storage','bulk','product']:
                p=y if f=='metrics' else dict(np.load(dest/(f+'_predictions.npz')))
                assert np.array_equal(p['truth'],y['truth']) and np.array_equal(p['reference'],y['reference'])
                for r in pd.read_csv(dest/(f+'.csv')).itertuples():
                    key=r.group+'_'+r.method if f in ('metrics','bulk') else r.method
                    assert np.sum(p[key]!=p['reference'])==r.changed
                    assert abs(r.accuracy-(p[key]==p['truth']).mean())<1.e-12
                    assert r.kl>=-1e-12
            z=dict(np.load(dest/'storage_predictions.npz'))
            np.testing.assert_array_equal(p['pooled256'],z['product'])
            m=load_model(srcpath(tag,seed)/'final.npz')
            pairs=[np.split(m[f'h.{i}.attn.c_attn'],3)[:2] for i in range(4)]
            packed=compress_qk(*(np.vstack(t) for t in zip(*pairs)),256)
            assert sum(l.size+r.size for l,r in packed)==65536
            tab=pd.read_csv(dest/'storage.csv').set_index('method')
            assert ' '.join(str(len(l)) for l,r in packed)==tab.loc['product','ranks']
    print('All primary and exploratory interventions verified against paired test decisions.')
if __name__=='__main__':
    if (BASE/'remote').is_dir():cross()
    if 'gh' not in sys.argv:audit()
