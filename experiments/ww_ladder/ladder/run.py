"""Execute the paired analysis, once per matrix, and retain all native outputs."""
import argparse
import collections
import concurrent.futures as futures
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
from .plan import plan,describe,key
from .sources import load_checkpoint
from .probes import PROBE_KEYS, prepare


def dump(path, obj):
    path.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,indent=1)+'\n')


def one(name, w, path, perm_seed):
    from .metrics import analyze_matrix
    return analyze_matrix(name,w,path,perm_seed)


def measure(record, directory, probes, table, pool, parallel):
    import torch
    from .forward import perplexities
    from .matrices import iter_matrices
    from .metrics import WW_SHA,OPTIONS
    summary={**describe(record),'complete':False,'pair_count':0,'matrix_count':0,'ppl':{},'errors':[],
             'weightwatcher_commit':WW_SHA,'code_commit':os.getenv('GITHUB_SHA','local')}
    start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as temp:
            config,state=load_checkpoint(record,temp)
            dump(directory/'source.json',record)
            dump(directory/'config.json',config)
            summary['weights_sha256']=record['files'][1]['sha256']
            summary['parameters']=sum(x.numel() for name,x in state.items() if x.ndim<=2 and name.endswith(('.weight','.bias')))
            tensor_log=[dict(key=k,shape=list(v.shape),dtype=str(v.dtype),matrix=v.ndim==2) for k,v in state.items()]
            dump(directory/'state_inventory.json',tensor_log)
            assert config.get('d_model',config.get('hidden_size'))==summary['width']
            assert config.get('n_layers',config.get('num_hidden_layers'))==summary['depth']
            assert sum(t['matrix'] for t in tensor_log)==summary['expected_raw']
        # The perplexities are checkpoint properties. Do not recompute for each PL fit.
        try:
            torch.set_num_threads(parallel)
            summary['ppl']=perplexities(config,state,probes)
            dump(directory/'perplexity.json',summary['ppl'])
        except Exception:
            (directory/'ppl_error.txt').write_text(traceback.format_exc())
            summary['errors'].append('perplexity')
        finally:
            torch.set_num_threads(1)
        print(key(record),{k:round(v['ppl'],4) for k,v in summary['ppl'].items()},flush=True)
        counts=collections.Counter()
        pending={}
        def collect():
            done,_=futures.wait(pending,return_when=futures.FIRST_COMPLETED)
            for fut in done:
                meta,path=pending.pop(fut)
                try:
                    rows=fut.result()
                    for tag in ('mle','slope_mp'):
                        row={**rows[tag],**describe(record),**meta,'estimator':tag}
                        table.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    if all(r.get('analysis_complete') for r in rows.values()):
                        if rows['mle']['num_traps']!=rows['slope_mp']['num_traps']:
                            raise ValueError('inconsistent paired trap counts')
                        required=['metrics.json','diagnostics.json','mle.csv','slope_mp.csv','spectra.npz','modes.csv.gz']
                        if not all((path/file).is_file() and (path/file).stat().st_size for file in required):
                            raise ValueError('missing matrix result files')
                        summary['pair_count']+=1
                    else:
                        summary['errors'].append(meta['matrix'])
                        print('Incomplete matrix',meta['matrix'],[r.get('analysis_error') for r in rows.values()],flush=True)
                except Exception:
                    (path/'runner_error.txt').write_text(traceback.format_exc())
                    summary['errors'].append(meta['matrix'])
                    traceback.print_exc()
        for i,(name,w,details) in enumerate(iter_matrices(config,state)):
            path=directory/f'{i:04d}'
            path.mkdir()
            # Same shuffle across time and paired fits of this named projection.
            seed=int.from_bytes(hashlib.sha256((record['repo']+'|'+name).encode()).digest()[:4],'big')
            meta=dict(matrix_id=i,matrix=name,rows=w.shape[0],cols=w.shape[1],**details)
            dump(path/'matrix.json',meta)
            counts[meta['kind']]+=1
            pending[pool.submit(one,name,w,path,seed)]=(meta,path)
            summary['matrix_count']+=1
            while len(pending)>=parallel+1:
                collect()
        while pending:
            collect()
        summary.update(raw_count=counts['raw'],derived_count=counts['derived'])
        summary['complete']=(not summary['errors'] and set(summary['ppl'])==set(PROBE_KEYS)
                             and counts['raw']==summary['expected_raw'] and counts['derived']==summary['expected_derived']
                             and summary['pair_count']==summary['matrix_count'])
    except Exception:
        (directory/'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        summary['errors'].append('checkpoint')
    summary['seconds']=round(time.monotonic()-start,3)
    dump(directory/'checkpoint.json',summary)
    return summary


def run(shard, dest, cache, parallel):
    import torch
    from .metrics import WW_SHA, OPTIONS
    records=plan()[shard]
    family=describe(records[0])['family']
    root=Path(dest)/shard
    raw=root/'raw'
    tables=root/'tables'/shard
    raw.mkdir(parents=True)
    tables.mkdir(parents=True)
    dump(tables/'expected.json',records)
    dump(tables/'environment.json',dict(sha=os.getenv('GITHUB_SHA','local'),attempt=os.getenv('GITHUB_RUN_ATTEMPT'),
        run=os.getenv('GITHUB_RUN_ID'),ww=WW_SHA,options=OPTIONS,torch=torch.__version__,python=platform.python_version()))
    probes={}
    try:
        probes,meta=prepare(family,cache)
        dump(tables/'probe_manifest.json',meta)
    except Exception:
        traceback.print_exc()
        (tables/'probe_error.txt').write_text(traceback.format_exc())
    ok=True
    with futures.ProcessPoolExecutor(max_workers=parallel,mp_context=mp.get_context('spawn')) as pool, \
            gzip.open(tables/'rows.jsonl.gz','wt',compresslevel=3) as table, (tables/'checkpoints.jsonl').open('w') as checkpoints:
        for record in records:
            with tempfile.TemporaryDirectory() as temp:
                directory=Path(temp)/key(record)
                directory.mkdir()
                result=measure(record,directory,probes,table,pool,parallel)
                bundle=raw/(key(record)+'.tar.gz')
                with tarfile.open(bundle,'w:gz',compresslevel=2) as archive:
                    archive.add(directory,arcname=key(record))
                with bundle.open('rb') as f:
                    result['archive_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
                result['shard']=shard
                print(json.dumps(result,allow_nan=False),file=checkpoints,flush=True)
                table.flush()
                ok &= result['complete']
                print(key(record),'pairs',result['pair_count'],'/',result['matrix_count'],
                      'seconds',result['seconds'],'complete',result['complete'],flush=True)
    return ok


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shard')
    parser.add_argument('--dest',default='out')
    parser.add_argument('--cache',default='.probe-cache')
    parser.add_argument('--parallel',type=int,default=3)
    args=parser.parse_args()
    sys.exit(0 if run(args.shard,args.dest,args.cache,args.parallel) else 1)
