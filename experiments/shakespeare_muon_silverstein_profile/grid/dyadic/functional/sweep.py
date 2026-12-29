"""Replay one optimizer-seed/schedule shard at all distinct sample ranks."""
from pathlib import Path
from collections import defaultdict
import csv, gzip, argparse, os, time
from weights import HERE,corpus
from perturb import Intervention,scores,compare,sampled
from plan import groups,fetch_state,lookup
from proposals import proposals
import numpy as np

def cohorts():
    families=defaultdict(list)
    for key,items in groups().items():
        g,s,t,source=key
        families[g,s].append((key,items))
    return sorted(families.items())

def table(path):
    def write(row):
        if not hasattr(write,'writer'):
            path.parent.mkdir(parents=True,exist_ok=True)
            write.f=path.open('w')
            write.writer=csv.DictWriter(write.f,fieldnames=list(row))
            write.writer.writeheader()
        write.writer.writerow(row)
        write.f.flush()
    return write

def run(args):
    splits=corpus()
    frozen=lookup()
    ranks=proposals(args.input)
    families=cohorts()
    (group,seed),records=families[args.shard]
    bases=table(args.output/f'base_{args.shard:02d}.csv')
    results=table(args.output/f'rank_{args.shard:02d}.csv')
    targets=table(args.output/f'target_{args.shard:02d}.csv')
    panel={name+'_panel':sampled(a,args.blocks,934230+j) for j,(name,a) in enumerate(splits.items())}
    full=dict(validation=splits['validation'],test=splits['test'])
    if args.full_train:full['train']=splits['train']
    measured=full if args.full_perturb else panel
    if args.full_perturb and not args.full_train:measured=dict(full,train_panel=panel['train_panel'])
    started=time.time()
    for key,items in records:
        g,s,t,src=key
        if args.step and t!=args.step:continue
        if args.only:items=[r for r in items if r['label'] in args.only]
        if not items:continue
        print(g,s,t,src,'spectra',len(items),'start',round(time.time()-started,1),flush=True)
        st,ref=fetch_state(key)
        assert np.array_equal(st['transformer.wte.weight'],st['lm_head.weight'])
        meta=dict(group=g,seed=s,step=t,source=src)
        base=scores(st,dict(**full,**panel))
        if ref is not None and abs(base['validation_nll']-ref)>=1.e-5:raise ValueError((key,ref,base))
        for r in items:
            if r['ppl'] and abs(base['validation_nll']-np.log(float(r['ppl'])))>=1.e-5:raise ValueError((key,r['ppl'],base))
        bases(dict(**meta,archived_validation_nll=ref,**base))
        n=0
        for row in items:
            label=row['label']
            if not ranks.get(label): raise ValueError('Missing ranks '+label)
            obj=Intervention(st,row,frozen)
            byrank=defaultdict(list)
            for method,rank in ranks[label].items(): byrank[rank].append(method)
            for rank,methods in sorted(byrank.items()):
                changed,stats=obj.change(rank)
                perf=compare(changed,measured,base)
                results(dict(**meta,label=label,role=row['role'],block=row['block'],n=len(obj.s),**stats,**perf))
                for method in methods: targets(dict(label=label,method=method,rank=rank))
                n+=1
            print(label,'ranks',len(byrank),'elapsed',round(time.time()-started,1),flush=True)
        print('complete',key,n,flush=True)
    if not hasattr(results,'f'): raise RuntimeError('Empty shard')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shard',type=int,choices=range(15))
    p.add_argument('--blocks',type=int,default=32)
    p.add_argument('--output',type=Path,default=HERE/'out')
    p.add_argument('--input',type=Path,nargs='+',default=[HERE/'ranks.csv.gz'])
    p.add_argument('--step',type=int)
    p.add_argument('--only',nargs='+')
    p.add_argument('--full-train',action='store_true')
    p.add_argument('--full-perturb',action='store_true')
    run(p.parse_args())
