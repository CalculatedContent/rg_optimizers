"""Extract per-mode metrics from real093-* artifacts and Modern-29M modes.csv.gz.
See README.md for source pins and preparation; no cloud access needed here."""
import argparse, csv, hashlib, json, gzip, lzma, zipfile, collections
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
METRICS=('entropy','ipr','ww_localization','max_mass')
def digest(arr):
    return hashlib.sha256(np.asarray(arr,dtype='<f8').tobytes()).hexdigest()
def save(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def get_data():
    data={};meta={}
    for block in ('atlas','extra'):
        data.update({k:np.asarray(v)[::-1] for k,v in json.loads((D.parent/(block+'.json')).read_text()).items()})
        meta.update({r['label']:r for r in csv.DictReader((D.parent/(block+'.csv')).open())})
    assert len(data)==len(meta)==1768
    return data,meta
def parsed(rows):
    grouped=collections.defaultdict(list)
    for r in rows:
        grouped[r['checkpoint'],r['layer']].append(r)
    for (cp,layer),g in grouped.items():
        g.sort(key=lambda r:(r['side'],int(r['mode'])))
        m=len(g)//2
        assert len(g)==2*m and all(r['side']=='uv'[i//m] and int(r['mode'])==i%m for i,r in enumerate(g))
        dims=[int(g[j]['dimension']) if 'dimension' in g[j] else int(g[j][field]) for j,field in ((0,'rows'),(m,'cols'))]
        x=np.array([float(r['eigenvalue']) for r in g]).reshape(2,m)
        assert np.array_equal(x[0],x[1]) and (np.diff(x[0])<=0).all()
        a=np.array([[float(r[t]) if r[t] not in (None,'') else np.nan for t in METRICS] for r in g]).reshape(2,m,4)
        for j in (0,1):
            ipr=a[j,:,1]
            ref=np.array([float(r['pr_normalized'] or 'nan') for r in g[j*m:(j+1)*m]])
            assert np.allclose(1/(ipr*dims[j]),ref,equal_nan=True)
        yield g[0],x[0],dims,a
def records(base,modern):
    for artid,tag,size,check in json.loads((D/'sources.json').read_text()):
        p=base/(tag+'.zip')
        assert p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==check[7:]
        with zipfile.ZipFile(p) as z:
            assert z.read('repo_sha.txt').strip()==b'b2208376c5e6f684b6ed44949b45d3cbdfa2e9a2'
            assert z.read('ww_sha.txt').strip()==b'13301de90abbefe97aafc47989fe060d699aea3b'
            with z.open('diagnostics/vectors.jsonl') as f:
                yield from ((tag,*r) for r in parsed(json.loads(line) for line in f))
    with modern.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='0de36f475976501a30c8ee6ac02641f3372cd96e22ca257d9da9af9381f6851a'
    with gzip.open(modern,'rt') as f:
        yield from (('modern-43452',*r) for r in parsed(
            dict(r,checkpoint='step-00043452',layer=r['matrix']) for r in csv.DictReader(f)))
def main(base,modern):
    data,meta=get_data()
    index=collections.defaultdict(list)
    for k,r in meta.items():index[int(r['m']),int(r['n'])].append(k)
    norms={k:np.linalg.norm(x) for k,x in data.items()}
    kept=[];audit=[];raw=[];seen=set()
    for tag,rec,x,dims,a in records(base,modern):
        options=index[tuple(sorted(dims))]
        norm=np.linalg.norm(x)
        errors=sorted((np.linalg.norm(data[k]-x)/norm,k) for k in options if abs(norms[k]/norm-1)<1e-5)
        matched=[(d,k) for d,k in errors if d<1e-10]
        status='ok' if len(matched)==1 else 'ambiguous' if matched else 'unmatched'
        dist,k=matched[0] if matched else ('','')
        if k in seen:status='repeated'
        record=dict(label=k,artifact=tag,checkpoint=rec['checkpoint'],layer=rec['layer'],
                    group=meta[k]['group'] if k else '',u_dim=dims[0],v_dim=dims[1],m=len(x),
                    relative_l2=dist,valid_modes=int(np.isfinite(a).all(axis=(0,2)).sum()),sha256=digest(a))
        if status=='ok':
            seen.add(k);kept.append(record);raw.append(a)
        else:audit.append(dict(**record,status=status))
    save('matches.csv',kept);save('unmatched.csv',audit)
    print(len(kept),collections.Counter(r['group'] for r in kept),len(audit),max(r['relative_l2'] for r in kept),flush=True)
    arr=np.concatenate([a.reshape(-1) for a in raw]).astype('<f8')
    chunks=lzma.compress(arr.view(np.uint8).reshape(-1,8).T.tobytes(),preset=1)
    (D/'parts').mkdir(exist_ok=True)
    for i in range(0,len(chunks),425000):
        (D/f'parts/modes.xz.{i//425000:03d}').write_bytes(chunks[i:i+425000])
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('modern',type=Path)
    args=ap.parse_args();main(args.source,args.modern)
