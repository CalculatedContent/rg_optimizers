"""Exploratory test of the adaptive MP lower-bulk fit. No retuning of inferred ranks."""
from transfer import *
from scipy.special import logsumexp
def get_mp():
    z=pd.read_csv(BASE/'adaptive'/'trained.csv')
    assert len(z)==420
    return z
def act(tag,seed):
    path=srcpath(tag,seed);m=load_model(path/'final.npz')
    dest=BASE/'runs'/f'{tag}_{seed}'
    t=pd.read_csv(dest/'ranks.csv').set_index('name')
    z=get_mp()
    z=z[(z.tag==tag)&(z.seed==seed)].set_index('name').loc[t.index]
    assert np.array_equal(z.k_WW,t.ww)
    dec={n:np.linalg.svd(m[key][sl].astype(float),full_matrices=False) for n,(key,sl) in layers(m).items()}
    c=Compare(corpus()[-1],m)
    rows=[];pred={'truth':c.y,'reference':c.ref};blocks={}
    for which in ['near','qk','matched']:
        sl=t[t.near if which=='near' else t.qk]
        if sl.empty:continue
        for method in ['lower','joint']:
            rr=z.loc[sl.index,'k_'+method].values.astype(int)
            if np.any(rr<=0):
                print('white-compatible, skipping',tag,seed,which,method,flush=True);continue
            if which=='matched':rr=apportion(rr,sl.ww.sum())
            r=dict(zip(sl.index,rr));label=which+'_'+method
            row,pred[label],blocks[label]=c.score(altered(m,dec,r))
            rows.append(dict(tag=tag,seed=seed,group=which,method=method,budget=sum(rr),names=' '.join(sl.index),ranks=' '.join(map(str,rr)),**row))
    pd.DataFrame(rows).to_csv(dest/'bulk.csv',index=False)
    np.savez_compressed(dest/'bulk_predictions.npz',**pred)
    np.savez_compressed(dest/'bulk_windows.npz',**blocks)
    print(tag,seed,len(rows),flush=True)
def mnist():
    z=get_mp();z=z[z.tag.str.startswith('MNIST')]
    f=BASE.parent/'github'/'setol-mnist-idx'
    import gzip
    raw=gzip.decompress((f/'t10k-images-idx3-ubyte.gz').read_bytes())
    X=np.frombuffer(raw,dtype='uint8',offset=16).astype(np.float32).reshape(-1,784)/255
    truth=np.frombuffer(gzip.decompress((f/'t10k-labels-idx1-ubyte.gz').read_bytes()),dtype='uint8',offset=8)
    rows=[]
    for (seed,lr),q in z.groupby(['seed','lr']):
        q=q.set_index('name').loc[['FC1','FC2']]
        tag='LR_'+str(round(100*lr))
        file=BASE.parent/'github'/('setol-'+tag.replace('_','-'))/tag/f'seed_{seed}'/'final.npz'
        w=dict(np.load(file))
        dec=[np.linalg.svd(w[str(i)+'.weight'].astype(float),full_matrices=False) for i in [0,2]]
        for method in ['baseline','WW','ERG','lower','joint']:
            r=[300,100] if method=='baseline' else q['k_'+method].astype(int).values
            if min(r)==0:continue
            v=X
            for i,(u,s,b) in enumerate(dec):
                a=r[i];mat=w[str(2*i)+'.weight'] if a==len(s) else ((u[:,:a]*s[:a])@b[:a]).astype('f')
                v=np.maximum(0,v@mat.T+w[str(2*i)+'.bias'])
            logits=v@w['4.weight'].T+w['4.bias']
            logp=log_softmax(logits.astype(float),axis=1)
            hat=logits.argmax(1);ce=-logp[np.arange(len(X)),truth].mean()
            if method=='baseline':ref=hat;old=logp;old_ce=ce
            rows.append(dict(seed=seed,lr=lr,method=method,k1=r[0],k2=r[1],correct=(hat==truth).sum(),
                             delta_pp=((hat==truth).sum()-(ref==truth).sum())/100,changed=(hat!=ref).sum(),ce=ce,delta_ce=ce-old_ce,kl=(np.exp(old)*(old-logp)).sum(1).mean()))
    d=pd.DataFrame(rows)
    prev=pd.read_csv(BASE.parent/'mnist/results/metrics.csv')
    b=d[d.method.isin(['WW','ERG'])].merge(prev[prev.split=='test'],left_on=['seed','lr','method'],right_on=['seed','lr','case'])
    assert len(b)==60 and (b.changed_x==b.changed_y).all() and (b.correct_x==b.correct_y).all()
    d.to_csv(BASE/'mnist_bulk.csv',index=False)
if __name__=='__main__':
    jobs=[(t,s) for s in range(1340,1345) for t in TAGS]
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS','4'))) as pool:pool.starmap(act,jobs)
    pd.concat([pd.read_csv(p) for p in sorted((BASE/'runs').glob('*/bulk.csv'))]).to_csv(BASE/'bulk.csv',index=False)
    mnist()
