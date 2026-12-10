"""Check variable-width native Q/K factors against the padded product baseline.
Run from within the extracted extension. No model fitting, no PyTorch required.
"""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.special import softmax,ndtr,logsumexp
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
import attention_budget as ref

def compact(model):
    """Use economy QR factors to reduce each 128-square SVD to 32-square."""
    m=dict(model)
    scores=[];pairs=[]
    for b in range(4):
        p=f'h.{b}.attn.'
        q,k,v=np.split(m.pop(p+'c_attn'),3,axis=0)
        m[p+'v']=v.copy()
        for qh,kh in zip(np.split(q,4),np.split(k,4)):
            a,r=np.linalg.qr(qh.T.astype('f8'),mode='reduced')
            c,t=np.linalg.qr(kh.T.astype('f8'),mode='reduced')
            u,s,vh=np.linalg.svd(r@t.T,full_matrices=False)
            L=a@u;R=c@vh.T
            assert np.allclose((L*s)@R.T,qh.T.astype('f8')@kh.astype('f8'),rtol=1e-9,atol=1e-10)
            pairs.append((L,R,s))
            scores.extend(s)
    these=np.argsort(-np.asarray(scores),kind='stable')[:256]
    ks=np.bincount(these//32,minlength=16)
    for i,((L,R,s),k) in enumerate(zip(pairs,ks)):
        a=f'h.{i//4}.attn.head{i%4}.'
        for name,Z in [('q',L),('k',R)]:
            m[a+name]=np.ascontiguousarray((Z[:,:k]*np.sqrt(s[:k])).T,dtype='f4')
    assert np.array_equal(m.pop('lm_head'),m['wte'])
    stored=sum(v.size for k,v in m.items() if '.head' in k)
    num=sum(v.size for v in model.values())-model['lm_head'].size
    actual=sum(v.size for v in m.values())
    assert stored==65536 and sum(ks)==256 and num==804096 and actual==738560
    return m,ks,stored,num,actual

def ln(x,w):
    z=x-x.mean(-1,keepdims=True)
    return z*(1/np.sqrt(np.mean(z*z,axis=-1,keepdims=True)+np.float32(1e-5)))*w

def native(test,m):
    """No zero padding. Q and K widths vary, values have width 32, scale stays fixed."""
    logits=[]
    for start in range(0,len(test)-1,64*32):
        end=min(start+64*32,len(test)-1)
        n=(end-start)//64
        for a,b,t in [(start,start+n*64,64),(start+n*64,end,(end-start)%64)]:
            if a>=b:continue
            tok=test[a:b].reshape(-1,t)
            x=m['wte'][tok]+m['wpe'][:t]
            mask=np.tri(t,dtype=bool)
            for j in range(4):
                p=f'h.{j}.'
                z=ln(x,m[p+'ln_1'])
                hs=[]
                for h in range(4):
                    key=p+f'attn.head{h}.'
                    q=z@m[key+'q'].T
                    k=z@m[key+'k'].T
                    s=(q@k.swapaxes(1,2))*np.float32(1/np.sqrt(32))
                    prob=softmax(np.where(mask,s,-np.inf),axis=-1)
                    value=z@m[p+'attn.v'][32*h:32*h+32].T
                    hs.append(prob@value)
                x=x+np.concatenate(hs,axis=-1)@m[p+'attn.c_proj'].T
                g=ln(x,m[p+'ln_2'])@m[p+'mlp.c_fc'].T
                x=x+(g*ndtr(g))@m[p+'mlp.c_proj'].T
            logits.append((ln(x,m['ln_f'])@m['wte'].T).reshape(-1,65))
    return np.concatenate(logits)

def verify(tag,seed,test):
    model=ref.load_model(ref.srcpath(tag,seed)/'final.npz')
    m,r,total,full,reduced=compact(model)
    # Plain product ignores the covariance. Supply placeholders to the padded reference.
    padded,pr=ref.product(model,{k+str(j):(None,None) for k in 'QK' for j in range(4)},'product',256)
    assert np.array_equal(r,pr)
    data=test if (tag,seed)==('sgdm',1340) else test[:4097]
    a=native(data,m)
    z=ref.forward(data,padded)
    assert a.shape==z.shape==(len(data)-1,65)
    d=a.astype(float)-z
    y=data[1:]
    def ce(x):
        return np.mean(logsumexp(x.astype(float),axis=1)-x[np.arange(len(y)),y])
    left=a.argmax(1);right=z.argmax(1)
    return dict(tag=tag,seed=seed,n=len(y),rank_sum=sum(r),ranks=' '.join(map(str,r)),min_rank=min(r),max_rank=max(r),qk_scalars=total,original_model=full,reduced_model=reduced,agreement=(left==right).mean(),disagree=int((left!=right).sum()),max_logit_error=np.abs(d).max(),rms_logit_error=np.mean(d*d)**.5,ce_native=ce(a),ce_padded=ce(z),ce_error=ce(a)-ce(z),native_correct=(left==y).sum(),padded_correct=(right==y).sum())

def main():
    _,_,test=ref.corpus()
    assert len(test)==55770
    rows=[]
    for s in range(1340,1345):
        for cohort in ['sgdm','adamw','long']:
            row=verify(cohort,s,test)
            print(cohort,s,row['disagree'],row['max_logit_error'],row['ce_error'],flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(HERE/'comparison.csv',index=False)
    print('Total',sum(r['n'] for r in rows),flush=True)
if __name__=='__main__':main()
