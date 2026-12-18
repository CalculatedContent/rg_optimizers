"""Measure randomization, centering and trap counts on all 810 crossover MLP matrices."""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, lzma, os, re, sys, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from recover import HERE, BASE, read, write, sha
sys.path.insert(0,str(BASE/'functional'));sys.path.insert(0,str(BASE/'randomize'))
from weights import load_pt

def tasks(folder):
    byname=defaultdict(list)
    cases={r['case']:r for r in read(HERE.parent/'cases.csv')}
    truth={r['case']:r for r in read(HERE.parent/'trap_calls.csv')}
    sources={r[1]:r for r in json.loads((HERE/'sources.json').read_text())}
    for r in read(HERE/'crosswalk.csv'):
        k=r['label'];c=r['case'];m=cases[c]
        if k.startswith('fm_'):
            setting,arm,seed,epoch,role=re.fullmatch('fm_(b[0-9]+_lr[0-9p]+)_(.+)_s([0-9]+)_e([0-9]+)_FC([123])',k).groups()
            name='Fashion-Retry01-Seed'+seed
            suffix='source_epoch_020.pt' if int(epoch)==20 else 'final.pt'
            member=f'runs/{setting.replace("p",".")}/{arm}/seed_{seed}/{suffix}'
            key=f'fc{role}.weight'
        else:
            lr,seed,role=re.fullmatch('setol_lr([0-9]+)_seed([0-9]+)(?:_final)?_fc([123])',k).groups()
            name='setol-LR-'+lr
            member=f'LR_{lr}/seed_{seed}/final.npz'
            key=f'{2*(int(role)-1)}.weight'
        assert r['checkpoint_sha256']==m['checkpoint_sha256']
        byname[name].append((r,m,truth[c],member,key))
    assert set(sources)==set(byname)
    return [(folder,sources[name],sorted(v,key=lambda q:q[3:])) for name,v in sorted(byname.items())]

def matrices(task):
    folder,(aid,tag,size,digest),items=task
    path=folder/f'{aid}.zip'
    with path.open('rb') as f:
        if path.stat().st_size!=size or hashlib.file_digest(f,'sha256').hexdigest()!=digest[7:]:raise ValueError(tag)
    with zipfile.ZipFile(path) as z:
        if tag.startswith('Fashion'):
            nested,=[n for n in z.namelist() if n.endswith('.zip')]
            source=zipfile.ZipFile(io.BytesIO(z.read(nested)))
        else:source=z
        prev=None
        for row,case,truth,member,key in items:
            if member!=prev:
                raw=source.read(member);checkpoint=sha(raw)
                if checkpoint!=row['checkpoint_sha256']:raise ValueError(member)
                if member.endswith('.pt'):
                    state=load_pt(raw);model=state['model']
                    assert int(state['epoch'])==int(float(case['epoch']))
                else:
                    with np.load(io.BytesIO(raw),allow_pickle=False) as f:model=dict(f)
                prev=member
            assert checkpoint==row['checkpoint_sha256']
            w=np.asarray(model[key],dtype=np.float64)
            assert sorted(w.shape)==[int(case['m']),int(case['n'])]
            yield row,case,truth,w
        if source is not z:source.close()

def worker(task):
    from core import measure
    rows=[];reps=[];vectors=[]
    for j,(row,case,truth,w) in enumerate(matrices(task)):
        label=row['label']
        out,records=measure(label,w)
        out.pop('relative_l2',None)
        assert [int(r['seed']) for r in records]==[19,37,59,83,107]
        if row['status']=='new':
            u,s,vt=np.linalg.svd(w,full_matrices=False)
            assert np.isclose((s*s).sum()/s[0]**2,float(case['stable_rank']),rtol=1e-10)
            def stats(v):
                p=v*v;p/=p.sum(1,keepdims=True);peak=p.max(1)
                return np.stack([-(p*np.log(np.maximum(p,1e-300))).sum(1)/np.log(p.shape[1]),
                        (p*p).sum(1),np.sqrt(p).sum(1)/np.sqrt(peak),peak],axis=-1)
            a=np.stack([stats(u.T),stats(vt)]).astype('<f8')
            assert np.all(np.isfinite(a)) and np.min(s*s)>1e-14*s[0]**2
            vectors.append((dict(label=label,case=case['case'],u_dim=w.shape[0],v_dim=w.shape[1],m=len(s),sha256=sha(a.tobytes())),a.tobytes()))
        cent=w-w.mean();x=np.linalg.svd(cent,compute_uv=False)[::-1]**2
        from core import shuffle,spectrum,distance
        for r in records:
            r['case']=case['case']
            r['ww_traps']=int(truth['seed_'+str(r['seed'])])
            r['center_distance']=distance(x,spectrum(shuffle(cent,np.random.RandomState(r['seed']))))
            reps.append(r)
        out.update(case=case['case'],status=row['status'],family=case['group'],layer=case['role'],
                   ww_hits=sum(r['ww_traps']>0 for r in records),
                   ww_disagreements=sum(r['raw_traps']!=r['ww_traps'] for r in records),
                   center_distance=records[0]['center_distance'],center_distance_mean=np.mean([r['center_distance'] for r in records]))
        rows.append(out)
        if (j+1)%12==0:print(task[1][1],j+1,'of',len(task[2]),flush=True)
    return rows,reps,vectors

def save(rows,reps,vectors):
    assert len(rows)==810 and len(reps)==4050 and len(vectors)==534
    write('randomized.csv',rows)
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(reps[0]),lineterminator='\n');w.writeheader();w.writerows(reps)
    blob=gzip.compress(buf.getvalue().encode(),mtime=0)
    for i in range(0,len(blob),420000):
        (HERE/f'permutation.csv.gz.{i//420000:02d}').write_bytes(blob[i:i+420000])
    write('vectors.csv',[a for a,b in vectors])
    raw=b''.join(b for a,b in vectors);blob=lzma.compress(b''.join(raw[j::8] for j in range(8)),preset=1)
    for i in range(0,len(blob),420000):
        (HERE/f'vectors.xz.{i//420000:02d}').write_bytes(blob[i:i+420000])
    print('Archived comparisons',len(reps),'disagreements',sum(r['ww_disagreements'] for r in rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path);ap.add_argument('--jobs',type=int,default=2)
    a=ap.parse_args()
    rows=[];reps=[];vectors=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for x,y,z in pool.map(worker,tasks(a.folder)):
            rows.extend(x);reps.extend(y);vectors.extend(z)
    save(rows,reps,vectors)
