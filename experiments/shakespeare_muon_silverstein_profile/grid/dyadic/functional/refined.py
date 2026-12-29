"""Paired replay of the six Silverstein refinements on the 240 Shakespeare atlas K/Q matrices."""
from pathlib import Path
import sys,time,multiprocessing as mp
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from weights import HERE,corpus
from plan import groups,fetch_state,lookup
from proposals import proposals
from perturb import sampled,scores,compare,Intervention

def freeze(source):
    sys.path.insert(0,str(HERE.parent/'starts'))
    from compare import load,pools
    keys=pd.read_csv(HERE.parent/'atlas.csv')
    keys=keys[keys.group.str.startswith(('SGDM','AdamW','Muon-'))]
    assert len(keys)==240
    d=pools(load([source]))
    d=d[d.label.isin(keys.label)].copy()
    assert len(d)==2400 and not d.duplicated(['label','method']).any(),len(d)
    d['method']='refine_'+d.method
    old=proposals([HERE/'ranks.csv.gz'])
    refs=['MLE_native','Slope_native','grid_AD']
    add=[dict(label=k,method=m,status='ok',rank=old[k][m]) for k in keys.label for m in refs]
    d=pd.concat([d,pd.DataFrame(add)],ignore_index=True)
    d=d.merge(keys[['label','group','seed','step','role','stage','block']],on='label',validate='many_to_one')
    d[['label','group','seed','step','role','stage','block','method','rank','alpha','status','source']].to_csv(
        HERE/'refined_plan.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})

def checkpoint(job):
    key,items=job
    state,_=fetch_state(key)
    base=scores(state,panels)
    rows=[]
    for r in items:
        label=r['label']
        obj=Intervention(state,r,ref)
        for k in sorted(set(ranks[label].values())):
            edited,stats=obj.change(k)
            perf=compare(edited,panels,base)
            rows.append(dict(label=label,**stats,**perf))
    print(key,len(rows),round(time.monotonic()-start,1),flush=True)
    return rows

def replay(workers):
    global ranks,ref,panels,start
    start=time.monotonic()
    ranks=proposals([HERE/'refined_plan.csv.gz'])
    assert len(ranks)==240
    ref=lookup()
    tokens=corpus()
    panels={name+'_panel':sampled(tokens[name],32,seed) for name,seed in [('validation',934231),('test',934232)]}
    jobs=[(k,[r for r in items if r['label'] in ranks]) for k,items in groups().items() if any(r['label'] in ranks for r in items)]
    assert len(jobs)==30 and all(len(rr)==8 for k,rr in jobs)
    print('target',sum(len(set(a.values())) for a in ranks.values()),len(jobs),flush=True)
    folder=HERE/'cache'/'refined'
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        blocks=[]
        for idx,rows in enumerate(pool.map(checkpoint,jobs)):
            block=pd.DataFrame(rows)
            block.to_csv(folder/f'{idx:02d}.csv',index=False)
            blocks.append(block)
    pd.concat(blocks).to_csv(HERE/'refined_replay.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    if len(sys.argv)>2:freeze(Path(sys.argv[2]))
    replay(int(sys.argv[1]))
