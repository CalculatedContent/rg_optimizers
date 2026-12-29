"""Direct WW 0.9.3 validation. Use --part 0..10 for independent archive shards."""
from probe import HERE, tasks, matrices, read
from pathlib import Path
import argparse, csv, hashlib, json, os, subprocess, tempfile
import numpy as np
import weightwatcher as ww
from weightwatcher.trap_analysis import analyze_traps

SEEDS=(19,37,59,83,107)
PIN='a1672e7d831eb473f03b016faa554cee8cbd3a55'
def model(w,folder,flat=False):
    if flat:
        np.save(folder/'weight.npy',w)
        config=dict(weights_dir=str(folder),layers={0:dict(name='W',longname='W',weightfile='weight.npy',
            biasfile=None,type='dense',dims=json.dumps(w.shape))})
        (folder/'ww_config.json').write_text(json.dumps(config))
        return str(folder)
    import torch
    net=torch.nn.Sequential(torch.nn.Linear(w.shape[1],w.shape[0],bias=False,dtype=torch.float64))
    with torch.no_grad():net[0].weight.copy_(torch.from_numpy(w.copy()))
    return net

def check_rand(net,w,seed):
    watcher=ww.WeightWatcher()
    watcher.set_model_(net)
    params=ww.DEFAULT_PARAMS.copy()
    params.update(min_evals=1,max_evals=50000,plot=False,randomize=True)
    params=watcher.normalize_params(params)
    layer,=[l for l in watcher.make_layer_iterator(model=net,layers=[],params=params) if l.has_weights and not l.skipped]
    watcher.apply_normalize_Wmats(layer,params)
    watcher.apply_esd(layer,params)
    np.random.seed(seed)
    watcher.apply_random_esd(layer,params)
    from core import shuffle,distance,spectrum
    reference=distance(spectrum(w),spectrum(shuffle(w,np.random.RandomState(seed))))
    return float(layer.rand_distance),float(reference)

def one(w,folder,flat,seeds):
    raw=model(w,folder,flat)
    first=check_rand(raw,w,seeds[0])
    wc=w-w.mean()
    second=check_rand(model(wc,folder,flat),wc,seeds[0])
    if flat:raw=model(w,folder,flat)
    for seed in seeds:
        rows,state=analyze_traps(ww.WeightWatcher(),model=raw,min_evals=1,max_evals=50000,rng=seed,
                     return_artifacts=True,trap_burden=False,compute_original_basis=False,
                     compute_original_trap_svd=False,compute_full_bulk_reference=False,plot=False)
        layer,=state['layers'].values()
        p=layer['permuted_ids']
        assert np.array_equal(p,np.random.RandomState(seed).permutation(w.size))
        assert len(rows)==len(layer['trap_mode_indices'])
        yield dict(seed=seed,native_traps=len(rows),fingerprint=layer['permute_fingerprint'],
                   rand_distance=first[0],raw_check=first[1],center_distance=second[0],center_check=second[1])

def main(a):
    if ww.__version__!='0.9.3':raise ValueError('Use WW 0.9.3 at '+PIN)
    folder=a.archives
    folder.mkdir(exist_ok=True,parents=True)
    batch=tasks(folder)[a.part]
    if a.download:
        dest=folder/f'{batch[1][0]}.zip'
        with dest.open('wb') as f:
            subprocess.run(['gh','api','repos/CalculatedContent/rg_optimizers/actions/artifacts/'+str(batch[1][0])+'/zip'],stdout=f,check=True)
    output=a.out
    output.mkdir(parents=True,exist_ok=True)
    failures=0;count=0;calls=0;writer=None
    with tempfile.TemporaryDirectory() as tmp,(output/f'mlp-native-{a.part:02d}.csv').open('w',newline='') as out:
        for i,(r,meta,truth,w) in enumerate(matrices(batch)):
            if a.limit and i>=a.limit:break
            count+=1
            for fact in one(w,Path(tmp),a.flat,SEEDS[:a.seeds]):
                calls+=1
                original=int(truth['seed_'+str(fact['seed'])])
                test=dict(case=r['case'],label=r['label'],**fact,archived_traps=original)
                mismatch=original!=fact['native_traps']
                mismatch|=not np.allclose([fact['rand_distance'],fact['center_distance']],
                             [fact['raw_check'],fact['center_check']],rtol=1e-7,atol=1e-10)
                failures+=int(mismatch)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(test));writer.writeheader()
                writer.writerow(test);out.flush()
            print(count,'of',len(batch[2]),'matrices',calls,'calls',failures,'differences',flush=True)
    assert count==(min(a.limit,len(batch[2])) if a.limit else len(batch[2])) and calls==count*a.seeds
    if failures:raise ValueError(f'{failures} disagreements with the archived detector or rand_distance reference')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--part',type=int,choices=range(11),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seeds',type=int,choices=range(1,6),default=5)
    p.add_argument('--download',action='store_true')
    p.add_argument('--flat',action='store_true',help='Use WW NumPy flat files if Torch is unavailable')
    main(p.parse_args())
