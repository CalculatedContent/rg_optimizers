"""Read SHA-pinned training archives. Restrict pickle classes and map PyTorch CPU tensors to NumPy."""
from pathlib import Path
import csv, os, io, pickle, zipfile, hashlib, json, codecs, collections
import urllib.request, time
import numpy as np

HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
ARCH={int(r['artifact']):r for r in csv.DictReader((HERE/'sources.csv').open())}
INPUT_SHA='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
ROOT='https://api.github.com/repos/CalculatedContent/rg_optimizers'
SG_BLOB='75898711e6cf39c8b47396d5e9bb3f682acd4121'
SG_REF='c98a8d5b6d5828da2b6c2fd2d98291dcc2997eb8'
SG_PATH='short_test_adamw_graft/experiments/2026-11-24_sgdm_replay/runs/seed_1344/checkpoints.zip'

def fetch(key):
    CACHE.mkdir(exist_ok=True)
    path=CACHE/('input.txt' if key=='input' else f'{key}.zip')
    if key=='input':
        url='https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    elif key=='sg1344':
        url=f'https://raw.githubusercontent.com/CalculatedContent/rg_optimizers/{SG_REF}/{SG_PATH}'
    else:
        url=f'{ROOT}/actions/artifacts/{key}/zip'
    def valid(p):
        if not p.exists(): return False
        if key=='sg1344':
            h=hashlib.sha1(f'blob {p.stat().st_size}\0'.encode())
            h.update(p.read_bytes())
            return h.hexdigest()==SG_BLOB
        with p.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()==(INPUT_SHA if key=='input' else ARCH[int(key)]['sha256'])
    if valid(path): return path
    tmp=path.with_suffix(f'.{os.getpid()}.part')
    for j in range(4):
        try:
            request=urllib.request.Request(url)
            token=os.environ.get('GH_TOKEN')
            if token and url.startswith(ROOT+'/'):
                request.add_unredirected_header('Authorization','Bearer '+token)
            with urllib.request.urlopen(request,timeout=120) as source, tmp.open('wb') as dest:
                while chunk:=source.read(1<<20):
                    dest.write(chunk)
            if not valid(tmp): raise ValueError('Checksum mismatch '+str(key))
            tmp.replace(path)
            return path
        except (OSError, ValueError):
            if j==3: raise
            time.sleep(2**(j+1))

def tensor(storage,offset,shape,stride,*_):
    return np.ndarray(shape, dtype=storage.dtype, buffer=storage, offset=storage.itemsize*offset,
                      strides=tuple(i*storage.itemsize for i in stride))

class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        return {('torch._utils','_rebuild_tensor_v2'):tensor,('torch','FloatStorage'):np.float32,
                ('torch','ByteStorage'):np.uint8,('torch','LongStorage'):np.int64,('torch','DoubleStorage'):np.float64,
                ('collections','OrderedDict'):collections.OrderedDict,('_codecs','encode'):codecs.encode,
                ('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                ('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                ('numpy','dtype'):np.dtype,('numpy','ndarray'):np.ndarray}[module,name]
    def persistent_load(self,arg):
        kind,dtype,key,place,n,*rest=arg
        if kind!='storage': raise ValueError(kind)
        if key not in self.stores:
            raw=self.z.read(self.prefix+'data/'+key)
            a=np.frombuffer(raw,dtype=dtype)
            if a.size!=n: raise ValueError(key)
            self.stores[key]=a
        return self.stores[key]

def load_pt(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name,=[i for i in z.namelist() if i.endswith('/data.pkl')]
        reader=Reader(io.BytesIO(z.read(name)))
        reader.z=z
        reader.prefix=name[:-8]
        reader.stores={}
        return reader.load()

def read(key,seed):
    with zipfile.ZipFile(fetch(key)) as z:
        if key==16453657998:
            checks=json.loads(z.read(f'seed_{seed}/checks.json'))
            for name,t in [('early',2000),('final',20000)]:
                with np.load(io.BytesIO(z.read(f'seed_{seed}/{name}.npz')),allow_pickle=False) as a:
                    yield t,dict(a),checks[name]['recorded']
            return
        if 'checkpoints.zip' in z.namelist() or 'checkpoint_latest.zip' in z.namelist():
            with zipfile.ZipFile(io.BytesIO(z.read('checkpoints.zip' if 'checkpoints.zip' in z.namelist() else 'checkpoint_latest.zip'))) as inner:
                targets=[inner.read(k) for k in inner.namelist() if k.endswith(('.pt',))]
        else:
            targets=[z.read(k) for k in z.namelist() if k.endswith(('checkpoint_latest.pt','last.pt','weights/step_020000.pt','checkpoint_20000.pt'))]
        if not targets: raise ValueError((key,z.namelist()[:10]))
        for raw in targets:
            c=load_pt(raw)
            if 'progress' not in c:
                if 'transformer.wte.weight' not in c: raise ValueError(key)
                yield 20000,c,None
                continue
            if int(c['identity']['seed'])!=seed: raise ValueError((key,seed))
            p=c['progress']
            if p.get('best_state') is not None: yield int(p['best_step']),p['best_state'],p['best_loss']
            t=int(p['step'])
            loss=next((r['validation_loss'] for r in p.get('history',[])+p.get('metrics',[]) if r['step']==t and 'validation_loss' in r),None)
            yield t,c['model'],loss

def corpus():
    text=fetch('input').read_text()
    d={c:i for i,c in enumerate(sorted(set(text)))}
    assert len(d)==65 and len(text)==1115394
    a=np.fromiter(map(d.get,text),dtype=np.int32)
    return dict(zip(['train','validation','test'],np.split(a,[int(.90*len(a)),int(.95*len(a))])))
