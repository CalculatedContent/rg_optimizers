"""Every near-two case with a zero classical rank gap, on the test split."""
from transfer import *
r=pd.read_csv(BASE/'ranks.csv')
t=r[r.near&(r.ww==r.erg)]
rows=[];pred={}
for a in t.itertuples():
    m=load_model(srcpath(a.tag,a.seed)/'final.npz')
    c=Compare(corpus()[-1],m)
    key,sl=layers(m)[a.name]
    u,s,v=np.linalg.svd(m[key][sl].astype(float),full_matrices=False)
    new=altered(m,{a.name:(u,s,v)},{a.name:a.ww})
    out,h,_=c.score(new)
    name=a.tag+str(a.seed)+a.name
    pred[name]=h;pred[name+'_ref']=c.ref;pred['truth']=c.y
    rows.append(dict(tag=a.tag,seed=a.seed,layer=a.name,alpha4=a.a4,ww_alpha=a.alpha_ww,k=a.ww,gap=0,full_correct=c.right.sum(),correct=(h==c.y).sum(),**out))
pd.DataFrame(rows).to_csv(BASE/'zero_gap.csv',index=False)
np.savez_compressed(BASE/'zero_gap.npz',**pred)
print(pd.DataFrame(rows).to_string(index=False))
