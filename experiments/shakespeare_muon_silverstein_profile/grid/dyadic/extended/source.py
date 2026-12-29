"""Cross-cohort manifests and reproducible inputs."""
from pathlib import Path
import hashlib,csv
import numpy as np
import pandas as pd
from crossover.additional import recover
from crossover.controls import replay
HERE=Path(__file__).resolve().parent
D=HERE.parent
def sources():
    meta={}
    data={}
    for typ,raw,path in [('real',recover.load(),D/'crossover/additional/manifest.csv'),('null',replay.load(),D/'crossover/controls/controls.csv')]:
        with path.open() as f:
            for r in csv.DictReader(f):
                label=r['label']
                assert label not in data
                x=np.asarray(raw[label],dtype='<f8')
                assert hashlib.sha256(x.tobytes()).hexdigest()==r['digest']
                assert len(x)==int(r['m']) and np.all(np.diff(x)>=0) and np.all(np.diff(x[x>1e-12*x[-1]])>0) and x[0]>=0
                resolved=int(np.sum(x>1e-12*x[-1]))
                if typ=='null':assert resolved==int(r['resolved'])
                meta[label]=dict(label=label,group=r['group'],kind=typ,m=int(r['m']),n=int(r['n']),
                    seed=r['seed'],step=r.get('step'),role=r.get('role','control'),resolved=resolved,excluded=len(x)-resolved,
                    digest=r['digest'],case=r.get('case',label),bitwise=int(r.get('bitwise',1)))
                data[label]=x
    assert len(data)==694
    orig=pd.concat([pd.read_csv(D/(part+'.csv'))[['label','digest']] for part in ['atlas','extra']])
    assert len(orig)==1768 and not (set(orig.label)&set(data)) and not (set(orig.digest)&{m['digest'] for m in meta.values()})
    return data,meta

def save(df,tag):
    df.to_csv(HERE/(tag+'.csv.gz'),index=False,float_format='%.14g',compression={'method':'gzip','mtime':0})
