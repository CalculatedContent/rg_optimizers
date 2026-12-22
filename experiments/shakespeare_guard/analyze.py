"""Verify and measure a complete seed. Write one CSV per seed and artifact metadata."""
import argparse, json, os, sys, time
import hashlib, platform, subprocess, shutil
from pathlib import Path
from collections import Counter
import torch
import pandas as pd
import numpy as np
from train import ARMS, STEPS, sha
from spectra import measure, matrices, WW_COMMIT


def analyze(seed, arm):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed=int(seed)
    start=time.time()
    root=Path('out')/arm
    base_path=Path('inputs')/f'{seed}.pt'
    base=torch.load(base_path,map_location='cpu',weights_only=True)
    metrics=pd.read_csv(root/'metrics.csv')
    config=json.loads((root/'config.json').read_text())
    assert config['data_sha256']==sha(Path('out/dataset.json'))
    assert config['input_sha256']==sha(Path('inputs/input.txt'))
    assert config['commit']==os.environ.get('TRAIN_SHA',config['commit'])
    assert list(metrics.step)==list(STEPS) and (metrics.arm==arm).all() and (metrics.seed==seed).all()
    assert (metrics.base_sha256==sha(base_path)).all()
    rows=[]
    for step in STEPS:
        if step==0 and arm!='guard': continue
        ck=root/f'{step}.pt' if step else base_path
        assert sha(ck)==metrics.loc[metrics.step==step,'sha256'].item()
        state=torch.load(ck,map_location='cpu',weights_only=True)
        if step: assert any(not torch.equal(t,base[k]) for k,t in state.items())
        batch=measure(state,base,seed,arm if step else 'base',step)
        assert len(batch)==(52 if step else 26)
        if seed==1340 and arm=="guard" and step==1024 and os.environ.get("WW_CACHE_KDE")=="1":
            os.environ["WW_CACHE_KDE"]="0"
            uncached=measure(state,base,seed,arm,step)
            os.environ["WW_CACHE_KDE"]="1"
            pd.testing.assert_frame_equal(pd.DataFrame(batch),pd.DataFrame(uncached),check_exact=True)
            print("EXACT_UNCACHED_PARITY",seed,arm,step,len(batch))
        rows.extend(batch)
        f=pd.DataFrame(batch)
        print('MEASURE',seed,arm,step,len(batch),f.alpha_slope.count(),f.alpha_mle.count(),f.traps.count(),round(time.time()-start,1),flush=True)
    pd.DataFrame(rows).to_csv(root/'spectra.csv',index=False)


def collect(seed):
    dest=Path('results')/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    src=Path('out')
    spectra=pd.concat([pd.read_csv(src/arm/'spectra.csv') for arm in ARMS],ignore_index=True)
    metrics=pd.concat([pd.read_csv(src/arm/'metrics.csv') for arm in ARMS],ignore_index=True)
    assert len(spectra)==26+52*(len(STEPS)-1)*len(ARMS)
    assert not spectra.duplicated(['seed','arm','step','kind','block','role']).any()
    assert metrics[metrics.step==0].test_lm_ppl.nunique()==1
    for key in ['alpha_slope','alpha_mle','traps','stable_rank']:
        assert spectra[key].notna().any(),key
    spectra.to_csv(dest/'spectra.csv',index=False)
    metrics.to_csv(dest/'metrics.csv',index=False)
    shutil.copy('inputs/manifest.json',dest/'manifest.json')
    shutil.copy('out/dataset.json',dest/'dataset.json')
    for arm in ARMS: shutil.copy(src/arm/'config.json',dest/f'{arm}.json')
    (dest/'provenance.json').write_text(json.dumps(dict(train_run=os.environ.get('TRAIN_ID'),analysis_run=os.environ.get('GITHUB_RUN_ID'),
        weightwatcher=WW_COMMIT,analysis_commit=os.environ.get('GITHUB_SHA'),
        hashes={p.name:sha(p) for p in dest.glob('*') if p.is_file() and p.name!='provenance.json'}),indent=2))
    print('COVERAGE',seed,spectra[['alpha_slope','alpha_mle','traps','stable_rank']].count().to_dict())
    print(spectra.query("step==1024 and kind=='dW' and block>=0").groupby(['arm','block'])[['alpha_slope','alpha_mle','traps']].mean().to_string())
    print(metrics.query('step==1024')[['arm','train_acc','test_acc','test_lm_ppl']].to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args()
    if args.arm: analyze(args.seed,args.arm)
    else:
        jobs=[subprocess.Popen([sys.executable,'-u',__file__,str(args.seed),'--arm',arm]) for arm in ARMS]
        rc=[job.wait() for job in jobs]
        if any(rc): raise RuntimeError(f"One or more arms failed: {rc}")
        collect(args.seed)
