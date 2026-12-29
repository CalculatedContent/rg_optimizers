"""Replay every material change on one CPU, varying only import and vector dispatch."""
import os,sys,json,csv,glob,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from importlib import import_module

def main():
    run=sys.argv[1]
    pkg='ww' if run=='source' else 'weightwatcher'
    fit_sharp_mp=import_module(pkg+'.WW_sharp_mp').fit_sharp_mp
    fit_silverstein=import_module(pkg+'.WW_silverstein').fit_silverstein
    xmap={}
    for p in glob.glob('results/*.jsonl'):
        for line in open(p):
            x=np.array(json.loads(line)['x'])
            xmap[hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()]=x
    ref=pd.read_csv('results/release_comparison.csv')
    rows=[]
    for r in ref[(ref.status!=ref.reference_status)|(abs(ref.delta_alpha)>.01)].itertuples():
        x=xmap[r.digest]
        out=dict(digest=r.digest,group=r.group,stage=r.stage,role=r.role,block=r.block,
                 method=r.method,reference_alpha=r.reference_alpha,replay_alpha=r.alpha,
                 run=run,processor=next(l.strip().split(':')[-1] for l in open('/proc/cpuinfo') if 'model name' in l),
                 avx512=np._core._multiarray_umath.__cpu_features__['AVX512F'])
        assert len(x) in [128,1280]
        try:
            mp=fit_sharp_mp(x,(len(x),len(x)))
            out.update(slope=mp['alpha'],mp_converged=mp['converged'])
            f=mp if r.method=='Slope-MP' else fit_silverstein(x,(len(x),len(x)))
            out.update(alpha=f['alpha'] if f['converged'] else np.nan,status='ok' if f['converged'] else 'no convergence',
                       spread=f.get('alpha_spread'),ks=f['tail_ks'],starts=f.get('n_valid_starts'))
        except ValueError as e:
            out.update(status=str(e),alpha=np.nan)
        rows.append(out)
    pd.DataFrame(rows).to_csv(run+'.csv',index=False)

if __name__=='__main__':main()
