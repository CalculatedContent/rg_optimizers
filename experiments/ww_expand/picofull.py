"""Measure every Pico block projection at pinned legacy revisions. No model execution.

python picofull.py picofull 0 20   # also accepts a subset CSV stem for retries
python picofull.py --plan        # reconstruct the 20-way round-robin input table
"""
import csv, gzip, hashlib, json, os, sys, shutil, tempfile, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WIDTH = {'Pico-11M':96,'Pico-65M':384,'Pico-181M':768}
# Pico decoder forward: w_2(silu(w_0(x)) * w_1(x)).
NAMES = {'K':'attention.k_proj','Q':'attention.q_proj','V':'attention.v_proj',
         'O':'attention.o_proj','up':'swiglu.w_1','gate':'swiglu.w_0','down':'swiglu.w_2'}

def plan():
    with gzip.open('archive/legacy/legacy_index.csv.gz','rt') as src:
        rows=[r for r in csv.DictReader(src) if r['family']=='Pico']
    assert len(rows)==len({r['uid'] for r in rows})==376
    assert all(int(r['step'])>0 and r['revision']==r['uid'] and len(r['weights_sha256'])==64 for r in rows)
    counts={m:sum(r['model']==m for r in rows) for m in WIDTH}
    assert list(counts.values())==[126,125,125]
    rows.sort(key=lambda r:(int(r['step']), WIDTH[r['model']]))
    for i in range(20):
        batch=rows[i::20]
        assert 18<=len(batch)<=19 and all(6<=sum(r['model']==m for r in batch)<=7 for m in WIDTH)
    fields='model repo main revision step tag available family axis seed uid weights_sha256 ppl eval_corpus depth'.split()
    with open('picofull.csv','w',newline='') as dst:
        writer=csv.DictWriter(dst,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r,main=r['branch_tip'],available=counts[r['model']],axis='step'))

def one(row,tmp,pool):
    import measure
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    w=WIDTH[row['model']]
    assert row['revision']==row['uid'] and row['family']=='Pico' and int(row['depth'])==12
    p=Path(hf_hub_download(row['repo'],'model.safetensors',revision=row['revision'],cache_dir=tmp))
    with p.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!=row['weights_sha256']:
        raise IOError(f"Weight SHA-256 mismatch for {row['uid']}: {sha}")
    fits=[]
    with safe_open(p,framework='pt',device='cpu') as model:
        names=set(model.keys())
        for block in range(12):
            prefix=f'pico_decoder.layers.{block}.'
            keys={role:prefix+leaf+'.weight' for role,leaf in NAMES.items()}
            actual={name for name in names if name.startswith(prefix) and len(model.get_slice(name).get_shape())==2}
            assert actual==set(keys.values()), (block,actual,set(keys.values())-actual)
            hidden=model.get_slice(keys['gate']).get_shape()[0]
            shapes={'K':(w//3,w),'Q':(w,w),'V':(w//3,w),'O':(w,w),
                    'gate':(hidden,w),'up':(hidden,w),'down':(w,hidden)}
            jobs=[]
            for role,name in keys.items():
                # The historical Pico runner loads each tensor via .float().
                # WW's accurate SVD casts float32 values to float64 internally.
                mat=model.get_tensor(name).float().double().contiguous().numpy()
                assert mat.shape==shapes[role],(name,mat.shape,shapes[role])
                jobs.append(pool.submit(measure.fit,(block,role,mat)))
            for job in jobs:fits.extend(job.result())
    assert len(fits)==168 and {(f['block'],f['role'],f['estimator']) for f in fits}=={
        (b,r,e) for b in range(12) for r in NAMES for e in ('mle','slope_mp')}
    assert sum('eigenvalues' in f for f in fits)==84
    row.update(ppl=float(row['ppl']),depth=12,step=int(row['step']))
    assert row['ppl']>0 and row['eval_corpus'].startswith('Paloma')
    return dict(**row,fits=fits,ww=os.environ['WW_REF'],bos_eval=None)

def run(tag,shard,n):
    import measure
    assert 0<=shard<n
    with open(tag+'.csv') as f:rows=list(csv.DictReader(f))
    dest=Path('out');dest.mkdir(exist_ok=True)
    shutil.copy('environment.txt',dest)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(abs,[-1,-2,-3]))
        for row in rows[shard::n]:
            out=dest/row['model'];out.mkdir(exist_ok=True)
            stem=out/str(row['step'])
            for attempt in range(3):
                try:
                    with tempfile.TemporaryDirectory() as folder:
                        data=one(row.copy(),Path(folder),pool)
                    payload=json.dumps(data,allow_nan=False).encode()
                    tmp=stem.with_suffix('.partial')
                    with gzip.open(tmp,'wb',compresslevel=4) as f:f.write(payload)
                    tmp.replace(stem.with_suffix('.json.gz'))
                    stem.with_suffix('.error.txt').unlink(missing_ok=True)
                    print('PASS',row['model'],row['step'],len(data['fits']),data['ppl'],flush=True)
                    break
                except Exception as e:
                    traceback.print_exc()
                    if isinstance(e,(AssertionError,ImportError,KeyError,ValueError,AttributeError,TypeError)) or attempt==2:
                        stem.with_suffix('.error.txt').write_text(traceback.format_exc()[-2400:]);break
                    time.sleep(5*(attempt+1))
if __name__=='__main__':
    if sys.argv[1:]==['--plan']:plan()
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
