"""Verify all endpoints, match paired training conditions, and estimate error curves."""
import csv, json, sys, hashlib, math
from pathlib import Path
import numpy as np
from audit_fit import SIZES, audit

def collect(directory, output):
    dest=Path(output)
    dest.mkdir(exist_ok=True,parents=True)
    raw={}
    for path in sorted(Path(directory).glob('*.json')):
        x=json.loads(path.read_text())
        row=x['metrics']
        s,n,m=row['seed'],row['n'],row['protocol']
        assert (s,n,m) not in raw
        assert len(set(x['indices']))==len(x['indices'])==n
        assert hashlib.sha256(json.dumps(x['indices']).encode()).hexdigest()==row['subset_sha']
        assert all(len(x[k])==size and all(0<=p<=1 for p in x[k])
                   for k,size in [('val_probs',512),('blind_probs',80),('grammar_probs',1024)])
        assert sum(x['blind_exact'])/80==row['blind_generated']
        assert math.isfinite(row['ppl']) and row['ppl']>1
        assert row['steps']==(500 if m=='fixed' else math.ceil(n/16))
        raw[s,n,m]=x
    seeds=range(1340,1345)
    assert len(raw)==45
    for s in seeds:
        assert len({raw[s,n,'fixed']['metrics']['base_sha'] for n in SIZES})==1
        prev=set()
        for n in SIZES:
            r=raw[s,n,'fixed']
            assert prev<set(r['indices'])
            prev=set(r['indices'])
            if n==8000:
                raw[s,n,'single']=r # One pass is exactly 500 steps, share this endpoint.
            else:
                alt=raw[s,n,'single']
                assert r['indices']==alt['indices']
                assert r['metrics']['base_sha']==alt['metrics']['base_sha']
    for mode in ['fixed','single']:
        rows=[dict(raw[s,n,mode]['metrics'],protocol=mode) for s in seeds for n in SIZES]
        with (dest/f'{mode}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:print('GUARD_MEASURED',json.dumps(row))
        fits={}
        for col in ['val_error','blind_error','grammar_error','blind_generated']:
            e=np.array([row[col] for row in rows]).reshape(len(seeds),len(SIZES))
            if col=='blind_generated':e=1-e
            fits[col if col!='blind_generated' else 'generated_error']=audit(SIZES,e)
        (dest/f'{mode}_fit.json').write_text(json.dumps(fits,indent=2,allow_nan=False))
        for metric,report in fits.items():
            print(mode,metric,'mean errors',report['mean_error'],'fit',report['fit'],'bootstrap',report['bootstrap'])

if __name__=='__main__':
    collect(sys.argv[1],sys.argv[2])
