"""Independently regenerate the after-teleport tensor hashes, using only pre-teleport states and public scale data."""
import json, sys, hashlib
from pathlib import Path
from analyze import ASSETS, download, HERE
ASSETS.update(json.loads((HERE/'scales.json').read_text()))
import torch
torch.set_num_threads(2)
step=int(sys.argv[1])
assert step in (50,500,1000,1800)
root=Path('out')
root.mkdir(exist_ok=True)
def show(x):
    if torch.is_tensor(x):return str(x.shape)
    if isinstance(x,dict):return (list(x.keys())[:4], show(next(iter(x.values()))))
    return (type(x).__name__,len(x),show(x[0]))
def get_scale(obj):
    if isinstance(obj,dict):
        for k in [step,str(step),f'{step:04d}',f'step{step:04d}']:
            if k in obj:obj=obj[k];break
    if torch.is_tensor(obj) and obj.shape[0]==4: obj=obj[[50,500,1000,1800].index(step)]
    if isinstance(obj,dict):obj=list(obj.values())
    if isinstance(obj,(tuple,list)):obj=torch.stack(obj)
    assert obj.numel()==12*3072
    return obj.reshape(12,3072)
def read(name):
    path=Path(name)
    download(name,path)
    return torch.load(path,map_location='cpu',weights_only=True)
if step==50:
    download('canonical_tensor_sha256.json',root/'canonical_tensor_sha256.json')
    download('materialize_after_checkpoints.py',root/'reference.txt')
c=read('teleport_scales_c.pt')
v=read('teleport_scales_cinv2.pt')
print(show(c),show(v))
(root/f'layout{step}.txt').write_text(str((show(c),show(v))))
c,v=get_scale(c),get_scale(v)
state=read(f'step{step:04d}_before_teleport.pt')
for i in range(12):
    f=f'blocks.{i}.mlp.'
    state[f+'fc.weight'].mul_(c[i,:,None])
    state[f+'fc.bias'].mul_(c[i])
    state[f+'proj.weight'].mul_(v[i,None,:])
d={name:hashlib.sha256(t.contiguous().numpy()).hexdigest() for name,t in state.items()}
data=dict(hashes=d,c_min=float(c.min()),c_max=float(c.max()))
(root/f'rebuilt{step}.json').write_text(json.dumps(data,indent=2)+'\n')
