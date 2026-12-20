"""WeightWatcher proper on the original FP32 matrices in the ten Fermion checkpoints."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json, os, re, sys, time, requests

HERE=Path(__file__).resolve().parent
ASSETS=json.loads((HERE/'assets.json').read_text())
WW='8a82ea0e8c9e46c3f347499b74e16080ef19e474'
JOB=sys.argv[1] if __name__=='__main__' else None

def download(filename, path):
    a=ASSETS[filename]
    for attempt in range(5):
        try:
            h=sha256()
            with requests.get(a['url'],stream=True,timeout=(25,120)) as r:
                if r.status_code!=200:raise IOError(f'HTTP {r.status_code}')
                with path.open('wb') as f:
                    for data in r.iter_content(2**20):
                        h.update(data)
                        f.write(data)
                if path.stat().st_size!=a['bytes'] or h.hexdigest()!=a['sha256']:
                    raise IOError('asset digest mismatch')
            return
        except (OSError,requests.RequestException) as ex:
            print('download failed',filename,attempt,type(ex).__name__,flush=True)
            if attempt==4:raise RuntimeError('failed asset validation: '+filename) from None
            time.sleep(4*2**attempt)

def resolve(name):
    if name in ('embed.weight','proj.weight','lm_head.weight'):
        return ('embed' if name=='embed.weight' else 'head',-1,(50304,768))
    m=re.fullmatch(r'blocks\.(\d+)\.(attn|mlp)\.(q|k|v|o|proj|fc)\.weight',name)
    if not m:raise ValueError(name)
    i,f,t=m.groups()
    if f=='attn':
        return (dict(q='Q',k='K',v='V',proj='O',o='O')[t],int(i),(768,768))
    return ('FC' if t=='fc' else 'Proj',int(i),(3072,768) if t=='fc' else (768,3072))

def run_chunk(chunk):
    import torch, numpy as np, weightwatcher as ww
    from safetensors.torch import save_file
    torch.set_num_threads(1)
    assert ww.__version__=='0.9.3' and os.environ['WW_SHA']==WW
    p=OUT/chunk
    p.mkdir(parents=True,exist_ok=True)
    names=CHUNKS[chunk]
    with TemporaryDirectory() as tmp:
        save_file({name:STATE[name].contiguous() for name in names},str(Path(tmp)/'model.safetensors'))
        watcher=ww.WeightWatcher(model=tmp)
        desc=watcher.describe(max_N=60000)
        desc.to_csv(p/'describe.csv',index=False)
        labels={s.removesuffix('.weight') for s in names}
        assert set(desc.name)==labels,(desc,labels)
        ids=list(map(int,desc.layer_id))
        assert len(ids)==len(set(ids))==len(labels)
        results={}
        for pkg in ('ww','sharp_mp'):
            d=watcher.analyze(layers=ids,pl_package=pkg,max_N=60000,plot=False)
            d.to_csv(p/(pkg+'.csv'),index=False)
            assert set(d.name)==labels and set(d.layer_id)==set(ids) and len(d)==len(ids)
            results[pkg]=d.set_index('name')
        spectra={}
        for name in names:
            role,i,shape=resolve(name)
            label=name.removesuffix('.weight')
            lid=int(desc.loc[desc.name==label,'layer_id'].item())
            if i>=0:
                x=np.sort(np.asarray(watcher.get_ESD(layer=lid),dtype=np.float64))
            else:
                # The get_ESD convenience method calls describe with a 50k cap.
                # Only for these 2 diagnostic spectra use a direct float64 SVD.
                # Both fitted alphas above are always from the analyze API.
                x=np.sort(np.linalg.svd(STATE[name].numpy().astype('float64'),compute_uv=False)**2)
            assert len(x)==768 and np.all(np.isfinite(x)) and x[0]>=0
            for method,d in results.items():
                row=d.loc[label]
                assert (row.layer_id,row.M,row.N,row.num_evals)==(lid,*sorted(shape),768)
                assert np.isclose(x[-1],row.lambda_max,rtol=2e-5) and np.isclose(x.sum(),row.norm,rtol=2e-5)
                print(JOB,chunk,role,method,row.status,row.alpha,flush=True)
            spectra[role]=x
        np.savez_compressed(p/'spectra.npz',**spectra)
    return chunk

if __name__=='__main__':
    import multiprocessing as mp
    import torch
    torch.set_num_threads(1)
    filename=JOB+'.pt'
    assert filename in ASSETS
    OUT=Path('out')/JOB
    OUT.mkdir(exist_ok=True,parents=True)
    file=Path('state.pt')
    download(filename,file)
    STATE=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
    assert isinstance(STATE,dict) and all(isinstance(w,torch.Tensor) for w in STATE.values())
    print('Tensors:',len(STATE),list(STATE)[:18],list(STATE)[-5:],flush=True)
    CHUNKS={}
    meta=dict(filename=filename,asset=ASSETS[filename],ww_commit=WW,n_parameters=sum(t.numel() for t in STATE.values()),weights={})
    for name,t in STATE.items():
        assert t.dtype==torch.float32 and t.device.type=='cpu'
        md={'sha256':sha256(t.contiguous().numpy()).hexdigest(),'shape':list(t.shape)}
        meta['weights'][name]=md
        if t.ndim!=2: continue
        role,i,shape=resolve(name)
        assert tuple(t.shape)==shape
        chunk=role if i<0 else f'block_{i:02d}'
        md.update(role=role,block=i,chunk=chunk)
        CHUNKS.setdefault(chunk,[]).append(name)
    (OUT/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    assert len(CHUNKS)==14 and sum(map(len,CHUNKS.values()))==74
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
        print('Completed',list(pool.map(run_chunk,sorted(CHUNKS))))
    if JOB=='step2265_raw':
        for fn in ('ww_preview.zip','verification_report.json'):
            download(fn,Path('out')/fn)
