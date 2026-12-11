"""Read plain CPU tensors in the frozen Shakespeare .pt archives without importing PyTorch."""
import pickle, collections, codecs, zipfile, io
import numpy as np

def tensor(store, offset, shape, stride, *other):
    # Verify bounds against the actual decompressed storage.
    assert offset>=0 and len(shape)==len(stride) and all(n>=0 for n in shape+stride)
    return np.ndarray(shape=shape, dtype=store.dtype, buffer=store, offset=offset*store.itemsize, strides=tuple(s*store.itemsize for s in stride))

class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed={('collections','OrderedDict'):collections.OrderedDict, ('numpy','dtype'):np.dtype,
                 ('numpy','ndarray'):np.ndarray, ('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                 ('_codecs','encode'):codecs.encode, ('torch','FloatStorage'):'<f4', ('torch','ByteStorage'):'|u1',
                 ('torch._utils','_rebuild_tensor_v2'):tensor}
        if (module,name) not in allowed:raise pickle.UnpicklingError((module,name))
        return allowed[module,name]
    def persistent_load(self, rec):
        kind,dtype,key,device,n=rec
        assert kind=='storage' and key.isdigit()
        if key not in self.storage:
            self.storage[key]=np.frombuffer(self.z.read(self.prefix+'data/'+key),dtype=dtype)
        assert len(self.storage[key])==n
        return self.storage[key]
    @classmethod
    def load_pt(cls,b):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            name,=[n for n in z.namelist() if n.endswith('/data.pkl')]
            r=cls(io.BytesIO(z.read(name)));r.z=z;r.prefix=name[:-8];r.storage={}
            return r.load()
def checkpoints(z):
    for n in z.namelist():
        if n.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as child:
                for name,ck in checkpoints(child):yield n+'/'+name,ck
        if n.endswith('.pt'):yield n, Reader.load_pt(z.read(n))
