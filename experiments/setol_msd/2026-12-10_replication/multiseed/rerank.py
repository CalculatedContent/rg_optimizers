"""Post-hoc sensitivity to a minimum of 20 candidate modes on two holdout failures.
This descriptive comparison uses the same validation text and cannot validate a new rule.
"""
from multiseed import *
def main():
    d=pd.read_csv(HERE/'cutoff_profiles.csv.gz')
    m=pd.read_csv(HERE/'metrics.csv')
    rows=[];pred={}
    for seed,label in [(1342,'K1'),(1344,'V2')]:
        t,_,_=prep(seed,HERE.parent/'github'/'sgdm-five')
        x=d[(d.seed==seed)&(d.name==label)]
        assert t.loc[label,'n_clipped']==0
        old=int(t.loc[label,'k_ww'])
        new=int(x[x.k>=20].sort_values(['ks_mle','k'],ascending=[True,False]).k.iloc[0])
        erg=int(t.loc[label,'k_erg'])
        runs=[]
        for group,labels in [('individual',[label]),('both',t[t.both].index.tolist())]:
            for variant,k in [('original',old),('minimum20',new),('use_erg',erg)]:
                key=tuple(sorted((n,k if n==label else int(t.loc[n,'k_ww'])) for n in labels))
                runs.append((group,variant,k,key))
        with mp.get_context('fork').Pool(4) as pool:
            for (group,variant,k,key),(metrics,hat) in zip(runs,pool.imap(worker,[r[-1] for r in runs])):
                if variant=='original':
                    case=(label if group=='individual' else group)+'_WW'
                    orig=m[(m.seed==seed)&(m.case==case)].iloc[0]
                    assert int(orig.different_top1)==metrics['different_top1'] and int(orig.correct)==metrics['correct']
                a=x[x.k==k].iloc[0]
                rows.append(dict(seed=seed,layer=label,group=group,variant=variant,k=k,ks=a.ks_mle,mle=a.alpha_mle,k_erg=erg,gap=erg-k,**metrics))
                pred[f'{seed}_{group}_{variant}']=hat
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'rerank.csv',index=False)
    np.savez_compressed(HERE/'rerank_predictions.npz',**pred)
    print(df[['seed','layer','group','variant','k','ks','gap','different_top1','delta_pp','delta_ce']].round(6).to_string(index=False))
if __name__=='__main__':main()

