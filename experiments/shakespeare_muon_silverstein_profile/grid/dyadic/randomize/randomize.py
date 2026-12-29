"""Run WW randomization on real checkpoint weights. Invocation directory is arbitrary."""
import os,sys,csv,time,hashlib,argparse,multiprocessing as mp,subprocess,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from core import measure
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path[:0]=[str(D.parent/'functional'),str(D.parent/'vectors')]

def checked(r,w):
    label=r['label']
    x=reference[label]
    assert np.all(np.diff(x)>0) and hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==r['digest'],label
    assert sorted(w.shape)==[int(r['m']),int(r['n'])]
    return measure(label,w,reference=x)

def process(job):
    if mode=='shakespeare':
        from weights import read
        from plan import target
        (seed,archive),states=job
        wanted=dict(states)
        for step,state,loss in read(archive,seed):
            for row in wanted.pop(step,[]):
                key,sl=target(row)
                yield checked(row,state[key][sl])
        if wanted:raise RuntimeError((archive,list(wanted)))
    else:
        from safetensors import safe_open
        key,row=job
        with safe_open(str(model),framework='numpy') as handle:
            a=handle.get_tensor(key)
            yield checked(row,a.reshape(len(a),-1))

def batch(job):
    return list(process(job))

def write(out,tag,jobs,workers,total):
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    completed=set()
    with (out/(tag+'.csv')).open('w') as f,(out/(tag+'_perms.csv')).open('w') as g:
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
            for i,block in enumerate(pool.map(batch,jobs,chunksize=1)):
                for summary,reps in block:
                    if not completed:
                        a=csv.DictWriter(f,fieldnames=list(summary));a.writeheader()
                        b=csv.DictWriter(g,fieldnames=list(reps[0]));b.writeheader()
                    assert summary['label'] not in completed and len(reps)==5
                    completed.add(summary['label'])
                    a.writerow(summary);b.writerows(reps)
                if mode=='shakespeare' or i%4==0:
                    f.flush();g.flush()
                    print(tag,len(completed),'/',total,round(time.monotonic()-start,2),flush=True)
    assert len(completed)==total
    print(tag,'done',total,flush=True)

def main(args):
    global reference,mode,model
    mode=args.cohort
    from plan import groups,lookup
    reference=lookup()
    if mode=='shakespeare':
        jobs={}
        for (group,seed,step,source),items in groups().items():
            if args.local and source=='sg1344':continue
            jobs.setdefault((seed,source),{})[step]=items
        total=sum(len(r) for steps in jobs.values() for r in steps.values())
        assert total==(764 if args.local else 790)
        write(args.out,mode+('_local' if args.local else ''),list(jobs.items()),args.workers,total)
    else:
        from jepa import manifest,MODELS
        variant=mode.removeprefix('jepa')
        _,rows=manifest(variant)
        rev,sha=MODELS[variant]
        print(mode,'manifest',len(rows),flush=True)
        if args.manifest_only:return
        with tempfile.TemporaryDirectory() as folder:
            model=args.model
            if not model:
                model=Path(folder)/'weights.safetensors'
                url=f'https://huggingface.co/facebook/ijepa_vith14_{variant}/resolve/{rev}/model.safetensors'
                subprocess.run(['curl','--proto','=https','--retry','4','--retry-all-errors','--connect-timeout','30','-fLsS','-o',str(model),url],check=True)
            with model.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('I-JEPA checksum mismatch')
            write(args.out,mode,list(rows.items()),args.workers,193)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',choices=['shakespeare','jepa1k','jepa22k'])
    p.add_argument('--out',type=Path,default=D/'out')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--model',type=Path)
    p.add_argument('--local',action='store_true',help='omit the one archive too large for the local connector')
    p.add_argument('--manifest-only',action='store_true',help='verify the JEPA manifest without fetching weights')
    main(p.parse_args())
