"""Recover mode statistics from pinned I-JEPA safetensors, one model per invocation."""
import argparse, hashlib, subprocess, tempfile
from pathlib import Path
import numpy as np
from extract import get_data, digest, D

MODELS={
    '1k': ('f157467ea509bc356ff9f61fd3c0d840eec5e04e','ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8'),
    '22k':('ba3c4513ca2b0f0c010f80ae2265b3dbe1083039','a4f270231ec442c39788b175a982d7fae0b0ede990271604ec0e8ef6989ff478'),
}
ROLES={'K':'attention.attention.key','Q':'attention.attention.query',
       'V':'attention.attention.value','O':'attention.output.dense',
       'mlp_up':'intermediate.dense','mlp_down':'output.dense'}

def manifest(variant):
    rev,sha=MODELS[variant]
    ref,meta=get_data()
    rows={}
    for label,row in meta.items():
        if row['group']!='JEPA-'+variant:continue
        b,role=int(row['block']),row['role']
        assert rev in row['source'] and digest(ref[label][::-1])==row['digest'],label
        if (b,role)==(-1,'patch'):
            key='embeddings.patch_embeddings.projection.weight'
            dims=(588,1280)
        else:
            assert 0<=b<32 and role in ROLES
            key=f'encoder.layer.{b}.{ROLES[role]}.weight'
            dims=(1280,5120 if role.startswith('mlp_') else 1280)
        assert key not in rows and dims==(int(row['m']),int(row['n']))
        rows[key]=row
    assert len(rows)==193
    return ref,rows

def records(path,variant,ref,rows):
    from safetensors import safe_open
    from augment import from_weight
    rev,sha=MODELS[variant]
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError(f'Unexpected I-JEPA {variant} checksum')
    with safe_open(str(path),framework='numpy') as model:
        if not (rows.keys()<=set(model.keys())):raise KeyError(rows.keys()-set(model.keys()))
        for i,(key,row) in enumerate(rows.items(),1):
            a=model.get_tensor(key)
            w=np.asarray(a,dtype=np.float64).reshape(len(a),-1)
            assert sorted(w.shape)==[int(row['m']),int(row['n'])]
            record=from_weight(row,'facebook/ijepa_vith14_'+variant,rev,w,ref)
            if not 0<=record[-1]<=1e-10:raise ValueError((key,record[-1]))
            if i%8==0:print(variant,i,'of',len(rows),flush=True)
            yield record

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('variant',choices=MODELS)
    ap.add_argument('--model',type=Path,help='Use this local safetensors file instead of downloading it')
    ap.add_argument('--manifest-only',action='store_true',help='Check spectrum hashes and tensor mapping offline')
    args=ap.parse_args();variant=args.variant
    ref,rows=manifest(variant)
    print(variant,len(rows),'manifest entries verified',flush=True)
    if args.manifest_only:return
    from augment import write_pack
    rev,_=MODELS[variant]
    url=f'https://huggingface.co/facebook/ijepa_vith14_{variant}/resolve/{rev}/model.safetensors'
    with tempfile.TemporaryDirectory(prefix='ijepa-') as tmp:
        path=args.model
        if path is None:
            path=Path(tmp)/'model.safetensors'
            subprocess.run(['curl','--proto','=https','--location','--fail','--silent','--show-error',
                     '--retry','4','--retry-all-errors','--connect-timeout','30','-o',str(path),url],check=True)
        write_pack('jepa'+variant,records(path,variant,ref,rows))

if __name__=='__main__':main()
