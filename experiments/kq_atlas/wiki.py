import csv,hashlib,json,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1])
history=list(csv.DictReader(open(root/'history.csv')))
best=min(history,key=lambda r:float(r['validation_ppl']))
final=max(history,key=lambda r:int(r['step']))
index={r['key']:r for r in csv.DictReader(open(root/'archive_index.csv'))}
with np.load(root/'archived_spectra.npz') as z,open('results/Modern29M.jsonl','w') as f:
    for stage,h in [('best',best),('final',final)]:
        step=int(h['step'])
        for b in range(6):
            for role in 'KQ':
                name=f's{step}_L{b}_{role}'
                x=np.sort(z[name]).astype('<f8')
                print(name,x.shape,x.dtype,flush=True)
                assert hashlib.sha256(x.tobytes()).hexdigest()==index[name]['sha256']
                print(json.dumps(dict(group='Modern29M',seed='42',step=step,stage=stage,
                    block=b,role=role,n=384,m=len(x),source=name,ppl=float(h['validation_ppl']),
                    raw_min=float(x.min()),zeros=int(sum(x<=0)),x=np.sort(x).tolist())),file=f)
