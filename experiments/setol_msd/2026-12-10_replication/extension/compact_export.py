"""Save real reduced-width weights and check them on all 55,769 test targets."""
from transfer import *
from reduced.verify_reduced import compact,native
def run(tag,seed):
    f=srcpath(tag,seed)/'final.npz'
    m=load_model(f)
    compacted,r,total,orig,new=compact(m)
    name=tag+'_'+str(seed)
    out=BASE/'packed'/(name+'.npz')
    np.savez_compressed(out,**compacted)
    z=dict(np.load(out,allow_pickle=False))
    ids=corpus()[-1];y=ids[1:]
    a=native(ids,z)
    ref=np.load(BASE/'runs'/name/'storage_predictions.npz')
    assert np.array_equal(y,ref['truth'])
    lp=log_softmax(a.astype(float),axis=1);ce=-lp[np.arange(len(y)),y].mean()
    h=a.argmax(1)
    score=pd.read_csv(BASE/'runs'/name/'storage.csv').query('method=="product"').iloc[0]
    assert score.ranks==' '.join(map(str,r))
    return dict(tag=tag,seed=seed,targets=len(y),input_scalars=orig,stored_scalars=new,qk_scalars=total,
        ranks=score.ranks,correct=(h==y).sum(),full_correct=(ref['reference']==y).sum(),
        different_full=(h!=ref['reference']).sum(),different_padded=(h!=ref['product']).sum(),ce=ce,
        delta_pp=100*((h==y).mean()-(ref['reference']==y).mean()),delta_ce=ce-score.full_ce,
        precision_delta_ce=ce-score.ce,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':
    (BASE/'packed').mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(5) as pool:rows=pool.starmap(run,[(t,s) for s in range(1340,1345) for t in TAGS])
    d=pd.DataFrame(rows)
    print(d.groupby('tag')[['different_full','different_padded','delta_pp','delta_ce']].mean().to_string())
    print('padded differences',d.different_padded.sum(),'max CE discrepancy',d.precision_delta_ce.abs().max())
    d.to_csv(BASE/'compact.csv',index=False)
