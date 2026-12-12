"""Rebuild tensor NPZs from the frozen, checksum-pinned Actions artifacts.
Use Python 3.12 + NumPy with python export_archives.py PATH_TO_ZIPS. Name ZIPs
by numeric artifact ID. GitHub repo is CalculatedContent/rg_optimizers.
Reads tensor storage directly without running or unpickling the checkpoint.
Only these two archived tensor layouts are supported.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import json,pickletools,hashlib,sys,re,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent/'input'
def digest(x):
    return hashlib.sha256(x).hexdigest()
def tensors(blob,ident):
    z=ZipFile(BytesIO(blob))
    prefix=next(n[:-8] for n in z.namelist() if n.endswith('data.pkl'))
    assert z.read(prefix+'byteorder')==b'little'
    expected={'transformer.wte.weight':(65,128),'transformer.wpe.weight':(64,128)}
    for j in range(4):
        for name,shape in [('ln_1',(128,)),('attn.c_attn',(384,128)),('attn.c_proj',(128,128)),('ln_2',(128,)),('mlp.c_fc',(512,128)),('mlp.c_proj',(128,512))]:
            expected[f'transformer.h.{j}.{name}.weight']=shape
    expected.update({'transformer.ln_f.weight':(128,),'lm_head.weight':(65,128)})
    fields=[];keys=[];nums=[]
    for op,v,_ in pickletools.genops(z.read(prefix+'data.pkl')):
        if op.name=='BINUNICODE' and v=='optimizer':break
        if op.name in ['GLOBAL','BINUNICODE']:fields.append(v)
        if op.name.startswith('BININT') and 'model' in fields:nums.append(v)
        if op.name=='BINUNICODE' and v.endswith('.weight'):keys.append(v)
    assert keys==list(expected)
    assert ident['arm'] in fields and ident['design_sha256'] in fields
    assert 'torch FloatStorage' in fields and 'torch ByteStorage' not in fields
    assert [v for v in fields if v.isdigit()]==[str(i) for i in range(len(expected))]
    arrays={};ints=[]
    for i,(k,shape) in enumerate(expected.items()):
        w=np.frombuffer(z.read(prefix+f'data/{i}'),dtype='<f4').reshape(shape)
        assert np.isfinite(w).all()
        ints.extend((w.size,0,*shape,*[d//4 for d in w.strides]))
        arrays[k]=w
    assert ints==nums
    return arrays
def run(meta,zdir):
    payload=(zdir/f"{meta['artifact']}.zip").read_bytes()
    assert digest(payload)==meta['sha256']
    z=ZipFile(BytesIO(payload))
    d=json.loads(z.read('design.json'))
    assert d['architecture']==dict(n_layer=4,n_head=4,n_embd=128,block_size=64,vocab_size=65,dropout=0.,bias=False)
    assert d['input_sha256']=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    r=json.loads(z.read(next(f for f in z.namelist() if f.endswith('result.json'))))
    ident=r['identity'];seed=ident['seed'];row=r['history'][-1];step=row['step']
    assert r['completed'] and str(seed) in meta['filename']
    if ident['arm']=='adamw':
        assert step==20000
        cohort='adamw'; archive='checkpoints.zip'; fn='checkpoint_20000.pt'
        check=json.loads(z.read('checkpoint_hashes.json'))[fn]
    else:
        assert ident['arm']=='sgdm' and step==100000
        cohort='long';archive='checkpoint_latest.zip';fn='last.pt'
        check=json.loads(z.read('archive_manifest.json'))['checkpoint_sha256']
    raw=ZipFile(BytesIO(z.read(archive))).read(fn)
    assert digest(raw)==check
    a=tensors(raw,ident)
    err={}
    for matrix in row['alpha']['matrices']:
        w=a[matrix['matrix']].astype('f8')
        err[matrix['matrix']]=float((np.linalg.svd(w,compute_uv=False)[0]**2)/matrix['fits'][0]['lambda_max']-1)
    assert max(map(abs,err.values()))<1.e-4
    out=ROOT/cohort/f'seed_{seed}'
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'final.npz',**a)
    (out/'design.json').write_bytes(z.read('design.json'))
    final=dict(loss=row['validation_loss'],recorded=row['validation_loss'],validation=row['validation'],test=row.get('test',r.get('endpoint',{}).get('metrics',{}).get('test')),relative_errors=err)
    result=dict(**meta,checkpoint_path=archive+'/'+fn,checkpoint_sha256=check,seed=seed,step=step,identity=ident,final=final,sha256_npz=digest((out/'final.npz').read_bytes()))
    (out/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(cohort,seed,step,final['loss'],max(map(abs,err.values())))
if __name__=='__main__':
    for meta in reversed(json.loads((ROOT/'artifacts.json').read_text())):run(meta,Path(sys.argv[1]))
