"""Recheck the actual reduced-space initializer, retaining both Slope-MP estimates."""
import hashlib,json
import numpy as np
import pandas as pd
from weightwatcher import WW_silverstein as ss, WW_sharp_mp as mp

def verify(root,out,all3,stage,keys):
    z=all3[all3.method=='Silverstein'].set_index(keys)
    errors=[]
    data=[]
    count=0
    for p in sorted(root.glob('real093-*/diagnostics/vectors.jsonl')):
        group={}
        with p.open() as f:
            for line in f:
                if not line.strip():continue
                r=json.loads(line)
                key=tuple(r[c] for c in keys)
                if r['side']=='u' and key in z.index:
                    group.setdefault(key,[]).append(r['eigenvalue'])
        for key,vals in group.items():
            r=z.loc[key]
            x=np.sort(np.asarray(vals,dtype='<f8'))[::-1].copy()
            assert len(x)==int(r['m'])
            assert hashlib.sha256(x.tobytes()).hexdigest()==r.spectrum_sha256
            y,d=ss._rank_profile(x)
            assert d['excluded_modes']==int(r.excluded_modes)
            assert len(y)==int(r.fit_rank)
            assert r.init_source=='sharp_mp'
            standalone=stage['alpha']['Slope_MP'].at[key]
            observed=r.init_raw
            # Unchanged spectra must still meet the original full-space check.
            if len(y)==len(x):target=standalone
            else:
                slope=mp.fit_sharp_mp(y,(len(y),int(r['n'])),backend='cpu')
                assert slope['converged']
                target=slope['alpha']
            same=lambda a,b:bool(np.isclose(a,b,rtol=1.e-8,atol=1.e-10))
            data.append(dict(zip(keys,key),excluded_modes=len(x)-len(y),standalone=standalone,
                             init_raw=observed,expected=target,full_check=same(standalone,observed),
                             resolved_check=same(target,observed),digest=r.spectrum_sha256))
            if not same(target,observed):errors.append(key)
            count+=1
    df=pd.DataFrame(data)
    df.to_csv(out/'initializer_check.csv',index=False)
    assert count==len(z) and not df.duplicated(keys).any()
    print('Initializer checks', count, 'full-space differences',int((~df.full_check).sum()),
          'unexplained differences',len(errors),flush=True)
    assert not errors, errors[:8]
