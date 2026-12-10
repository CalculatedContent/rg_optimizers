"""Exploratory WW-like pooled score-product and balanced-factor selection.
Calibration-free comparisons. Four heads pooled inside each block.
The layer's exact 32-dimensional scaling is held throughout.
"""
from transfer import *
def test_one(tag,seed):
    src=srcpath(tag,seed);m=load_model(src/'final.npz')
    dest=BASE/'runs'/f'{tag}_{seed}'
    c=Compare(corpus()[-1],m)
    heads=[];records=[];evals={};cuts={};rows=[]
    for block in range(4):
        key=f'h.{block}.attn.c_attn'
        Q,K,_=np.split(m[key].astype(float),3)
        vals=[]
        for h in range(4):
            sl=slice(h*32,h*32+32)
            B=Q[sl].T@K[sl]
            u,s,v=np.linalg.svd(B,full_matrices=False)
            assert s[31]>1e-10 and s[32]<1e-9
            L=(u[:,:32]*np.sqrt(s[:32])).T
            R=np.sqrt(s[:32])[:,None]*v[:32]
            assert np.allclose(L.T@R,B,atol=1e-9)
            heads.append((key,h,L,R))
            vals.append(s[:32])
        vals=np.array(vals);evals['block'+str(block)]=vals
        for power,label in [(1,'balanced'),(2,'score')]:
            x=np.sort(vals.ravel())[::-1]**power
            # The scale retained here is the unscaled score operator before softmax.
            ans=ww(x[None,:]);j=int(ans['dropped'][0])
            r=decide(x,j)
            records.append(dict(tag=tag,seed=seed,block=block,law=label,drop=j,**r))
            for meth in ('ww','erg'):
                cuts.setdefault(label+'_'+meth,[]).extend(by_score(vals,int(r[meth])))
    a=np.vstack([evals[k] for k in evals])
    for b in (128,256,384,512):cuts['pooled'+str(b)]=by_score(a,b)
    pred={'reference':c.ref,'truth':c.y};blocks={}
    for label,r in cuts.items():
        new=m.copy()
        for (key,h,l,z),k in zip(heads,r):
            if new[key] is m[key]:
                new[key]=m[key].copy();new[key][:256]=0
            new[key][h*32:h*32+k]=l[:k]
            new[key][128+h*32:128+h*32+k]=z[:k]
        score,pred[label],blocks[label]=c.score(new)
        rows.append(dict(tag=tag,seed=seed,method=label,units=sum(r),storage=256*sum(r),ranks=' '.join(map(str,r)),full_ce=c.ce.mean(),**score))
    pd.DataFrame(rows).to_csv(dest/'product.csv',index=False)
    pd.DataFrame(records).to_csv(dest/'product_ranks.csv',index=False)
    np.savez_compressed(dest/'product_singular.npz',**evals)
    np.savez_compressed(dest/'product_predictions.npz',**pred)
    np.savez_compressed(dest/'product_windows.npz',**blocks)
    print(tag,seed,[(r['method'],int(r['units']),int(r['changed'])) for r in rows],flush=True)
if __name__=='__main__':
    with mp.get_context('fork').Pool(int(os.getenv('WORKERS','4'))) as pool:
        pool.starmap(test_one,[(t,s) for s in range(1340,1345) for t in TAGS])
    for key in ['product_ranks','product']:
        d=pd.concat([pd.read_csv(f) for f in sorted((BASE/'runs').glob('*/'+key+'.csv'))])
        assert len(d)==120
        d.to_csv(BASE/(key+'.csv'),index=False)
    print(d.groupby(['tag','method'])[['units','kl','changed','delta_ce','delta_pp']].mean().to_string())
