"""Exploratory comparison at 65,536 stored Q/K scalars for every run.
Each rank in any 128x128 matrix takes 256 scalars in factored form.
Evaluate padded weights only, preserving the original 1/sqrt(32) attention scale.
"""
from transfer import *
def moments(m,train):
    data=train[:8193];X=[[] for _ in range(4)]
    for tok,_ in batch_triples(data,32):
        x=m['wte'][tok]+m['wpe'][:tok.shape[1]]
        for b in range(4):
            z=layer_norm(x,m[f'h.{b}.ln_1'])
            X[b].append(z.reshape(-1,128))
            if b<3:x=run_block(x,m,b)
    C={}
    for b in range(4):
        v=np.vstack(X[b]).astype(float)
        assert len(v)==8192
        for p,w in [('Q',v),('K',v-v.mean(axis=0))]:
            cov=(w.T@w)/len(w)
            d,u=np.linalg.eigh(cov);d=np.maximum(d,0)+d.mean()*1e-6
            C[p+str(b)]=((u*np.sqrt(d))@u.T,(u*(1/np.sqrt(d)))@u.T)
    return C
def product(m,C,method,budget):
    proj=[];opt=method=='product_cov'
    for b in range(4):
        key=f'h.{b}.attn.c_attn'
        q,k,_=np.split(m[key].astype(float),3)
        a,ai=C['Q'+str(b)]
        d,di=C['K'+str(b)]
        for h in range(4):
            sl=slice(32*h,32*(h+1))
            H=q[sl].T@k[sl]
            u,s,v=np.linalg.svd(a@H@d if opt else H,full_matrices=False)
            if opt:u=ai@u;v=v@di
            Left=(u[:,:32]*np.sqrt(s[:32])).T
            Right=np.sqrt(s[:32])[:,None]*v[:32]
            assert np.linalg.norm(Left.T@Right-H)/np.linalg.norm(H)<1e-7
            proj.append((b,h,Left,Right,s[:32]))
    r=by_score(np.array([p[4] for p in proj]),budget)
    new=m.copy()
    for (b,h,l,z,_),k in zip(proj,r):
        key=f'h.{b}.attn.c_attn'
        if new[key] is m[key]:
            new[key]=m[key].copy()
            new[key][:256]=0
        new[key][h*32:h*32+k]=l[:k]
        new[key][128+h*32:128+h*32+k]=z[:k]
    return new,r
def check(tag,seed):
    path=srcpath(tag,seed)
    m=load_model(path/'final.npz')
    train,val,test=corpus()
    C=moments(m,train)
    names=[p+str(b) for b in range(4) for p in 'QK']
    dec={};weighted={}
    for n in names:
        key,sl=layers(m)[n]
        w=m[key][sl].astype(float)
        dec[n]=np.linalg.svd(w,full_matrices=False)
        c,ic=C[n]
        l,s,r=np.linalg.svd(w@c,full_matrices=False)
        weighted[n]=(l,s,r@ic)
        assert np.allclose((l*s)@(r@ic),w,atol=1e-8)
    c=Compare(test,m)
    dest=BASE/'runs'/f'{tag}_{seed}'
    tab=pd.read_csv(dest/'ranks.csv').set_index('name').loc[names]
    budget=256
    pred={'truth':c.y,'reference':c.ref};blocks={}
    rows=[]
    for method in ('ww','erg','uniform','energy','weight_cov','product','product_cov'):
        if method.startswith('product'):
            new,r=product(m,C,method,budget)
        else:
            use=weighted if method=='weight_cov' else dec
            if method in ['ww','erg']:r=apportion(tab[method].values,budget)
            elif method=='uniform':r=np.repeat(32,8)
            else:r=by_score(np.stack([use[n][1] for n in names]),budget)
            new=altered(m,use,dict(zip(names,r)))
        assert sum(r)==budget
        score,pred[method],blocks[method]=c.score(new)
        rows.append(dict(tag=tag,seed=seed,method=method,units=budget,storage=budget*256,ranks=' '.join(map(str,r)),full_ce=c.ce.mean(),full_acc=c.right.mean(),**score))
    pd.DataFrame(rows).to_csv(dest/'storage.csv',index=False)
    np.savez_compressed(dest/'storage_windows.npz',**blocks)
    np.savez_compressed(dest/'storage_predictions.npz',**pred)
    print(tag,seed,[(r['method'],round(r['kl'],5),r['changed']) for r in rows],flush=True)
if __name__=='__main__':
    jobs=[(t,s) for s in range(1340,1345) for t in TAGS]
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS','4'))) as pool:pool.starmap(check,jobs)
    d=pd.concat([pd.read_csv(f) for f in sorted((BASE/'runs').glob('*/storage.csv'))])
    assert len(d)==105
    d.to_csv(BASE/'storage.csv',index=False)
    print(d.groupby(['tag','method'])[['kl','changed','delta_ce','delta_pp']].mean().round(7).to_string())
