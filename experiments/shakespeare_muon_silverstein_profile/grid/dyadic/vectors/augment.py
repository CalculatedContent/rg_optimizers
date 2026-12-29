"""Supplement archived summaries with float64 SVDs of verified real checkpoints."""
import csv, sys, lzma
import numpy as np
from extract import D,save,get_data,digest
sys.path.insert(0,str(D.parent/'functional'))


METRICS=('entropy','ipr','ww_localization','max_mass')
def stats(v):
    p=v*v
    p/=p.sum(1,keepdims=True)
    peak=p.max(1)
    return np.stack([-np.sum(p*np.log(np.maximum(p,1e-300)),1)/np.log(p.shape[1]),
                     np.sum(p*p,1),np.sqrt(p).sum(1)/np.sqrt(peak),peak],axis=-1)
def format_modes(u,s,vt):
    a=np.stack([stats(u.T),stats(vt)])
    a[:,s*s<=1e-14*s[0]**2]=np.nan
    return a
def write_pack(kind,records):
    raw=[];seen=set();rows=[]
    for row,tag,checkpoint,u,s,vt,e in records:
        k=row['label']
        assert k not in seen and e<=1e-10 and len(s)==int(row['m'])
        seen.add(k)
        a=format_modes(u,s,vt)
        rows.append(dict(label=k,artifact=tag,checkpoint=checkpoint,layer=row['role'],
            group=row['group'],u_dim=len(u),v_dim=vt.shape[1],m=len(s),relative_l2=e,
            valid_modes=int(np.isfinite(a).all(axis=(0,2)).sum()),sha256=digest(a)))
        raw.append(a.reshape(-1))
    if not rows:return
    stream=np.concatenate(raw).astype('<f8')
    compressed=lzma.compress(stream.view(np.uint8).reshape(-1,8).T.tobytes(),preset=1)
    (D/'parts').mkdir(exist_ok=True)
    for i in range(0,len(compressed),425000):
        (D/f'parts/{kind}.xz.{i//425000:03d}').write_bytes(compressed[i:i+425000])
    save(f'{kind}.csv',rows)
    print(kind,len(rows),'spectra,',len(stream)//4,'vectors, max relative L2',max(r['relative_l2'] for r in rows),flush=True)
def shakespeare(sg_only=False):
    from plan import groups,lookup,fetch_state,factors
    from weights import CACHE
    known={r['label'] for r in csv.DictReader((D/'matches.csv').open())}
    ref=lookup()
    for key,items in groups().items():
        todo=[r for r in items if r['label'] not in known]
        if not todo or (key[-1]=='sg1344') != sg_only:continue
        if not sg_only and not (CACHE/(str(key[-1])+'.zip')).exists(): raise RuntimeError(key)
        st,_=fetch_state(key)
        for r in todo:
            yield r,key[-1],f'{key[0]}:s{key[1]}:t{key[2]}',*factors(st,r,ref)
        print(key,len(todo),flush=True)
def from_weight(row,tag,cp,w,ref):
    u,s,vh=np.linalg.svd(np.asarray(w,dtype=float),full_matrices=False)
    y=ref[row['label']]
    e=np.linalg.norm(s*s-y)/np.linalg.norm(y)
    return row,tag,cp,u,s,vh,e
if __name__=='__main__':
    if sys.argv[1:]==['--sg1344']:write_pack('sg1344',shakespeare(True))
    else:write_pack('language',shakespeare())
