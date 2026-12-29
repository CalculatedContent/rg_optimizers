"""Read verified checkpoint tensors without executing PyTorch's pickle."""
import argparse,io,json,pickletools,zipfile
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 with zipfile.ZipFile(a.archive) as outer:
  design=json.loads(outer.read('design.json'))
  status=json.loads(outer.read('status.json'))
  assert design['config']=='control' and design['seed']==1340 and status['step']==547250,(design,status)
  inner=outer.read('muon/seed_1340/last.pt')
 out={}
 with zipfile.ZipFile(io.BytesIO(inner)) as z:
  ops=pickletools.genops(z.read('last.pt/data.pkl'))
  keys={f'transformer.h.{i}.attn.c_attn.weight':i for i in range(4)}
  for op,key,pos in ops:
   if isinstance(key,str) and key in keys:
    block=keys.pop(key);region=[next(ops) for _ in range(28)]
    ids=[v for op,v,pos in region if op.name=='BINUNICODE']
    if len(ids)!=1 or not ids[0].isdigit():raise ValueError(f'Unexpected storage layout: {key}')
    raw=z.read('last.pt/data/'+ids[0]);w=np.frombuffer(raw,dtype='<f4')
    if len(w)!=384*128:raise ValueError(f'Unexpected tensor shape: {key}')
    for role,mat in zip(('Q','K','V'),np.split(w.reshape(384,128),3)):
     if role!='V':out[f'{role}{block}']=mat.copy()
    if not keys:break
  assert not keys
 np.savez(a.output,**out)
 print('Extracted eight K/Q matrices for seed 1340, step 547250.')
if __name__=='__main__':main()
