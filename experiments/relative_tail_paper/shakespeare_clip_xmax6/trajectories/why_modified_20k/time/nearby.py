"""Refit archived modified AdamW states and replay only the first 1000 post-20k updates."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
from types import SimpleNamespace
for n in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[n]="1"
os.environ["SHORT_GPT_DEVICE"]="cpu"
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=range(1340,1345),required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--continuation',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    sys.path[:0]=[str(args.continuation.resolve()),str(args.source.resolve()/'2026-11-28_sgdm_100k'),str(args.adapter.resolve())]
    import continue_run as frozen
    import continue_adam as adam
    from adapter import eigenvalues_from_matrix,fit_spectrum
    seed=args.seed;opts=SimpleNamespace(arm='modified',seed=seed,parent=args.checkpoint)
    identity=next(r for r in json.loads(args.manifest.read_text()) if r['arm']=='modified' and r['seed']==seed)
    frozen.launcher.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run=frozen.run;run.runtime.DEVICE='cpu';run.runtime.initialize();run.RATIO=400.0
    original=adam.load_parent(opts,identity,torch)
    with ZipFile(args.checkpoint) as z:
        early=torch.load(io.BytesIO(z.read('checkpoint_2000.pt')),map_location='cpu',weights_only=False)
    assert early['progress']['step']==2000 and early['identity']['seed']==seed
    data=run.base.load_data(frozen.SOURCE/'data/input.txt')
    ref=pd.read_csv(args.reference).query("arm=='modified' and seed==@seed").set_index(['step','layer'])
    args.out.mkdir(exist_ok=True,parents=True)
    records=[];observations=[];seen=set()
    def observe(model,step,origin):
        if step in seen:return
        seen.add(step)
        mode=model.training
        test=run.base.full_eval(model,data['test']);validation=run.base.full_eval(model,data['validation']);model.train(mode)
        spectra={}
        for key,w in model.named_parameters():
            if w.ndim!=2:continue
            values=eigenvalues_from_matrix(w);spectra[key]=values
            raw,_,fixed=fit_spectrum(values)
            old=ref.loc[(step,key)]
            delta_alpha=raw['alpha']-old.alpha;delta_D=raw['D']-old.D
            for f in [raw,fixed]:
                records.append(dict(arm='modified',seed=seed,step=step,origin=origin,layer=key,
                        archived_alpha=old.alpha,archived_D=old.D,archived_k=old.k,archived_N=old.N,
                        delta_untrimmed_alpha=delta_alpha,delta_untrimmed_D=delta_D,**f))
        assert len(spectra)==18
        np.savez_compressed(args.out/f'modified_{seed}_{step}.npz',**spectra)
        observations.append(dict(arm='modified',seed=seed,step=step,origin=origin,test_loss=test['loss_nats_per_character'],
                                 test_ppl=np.exp(test['loss_nats_per_character']),validation_loss=validation['loss_nats_per_character'],
                                 validation_ppl=np.exp(validation['loss_nats_per_character'])))
        pd.DataFrame(records).to_csv(args.out/'fits.csv',index=False,float_format='%.12g')
        pd.DataFrame(observations).to_csv(args.out/'evaluations.csv',index=False,float_format='%.12g')
        print(seed,step,origin,observations[-1]['test_ppl'],flush=True)
    # Evaluate the stored model at 2k and either validation-best state if distinct.
    # Their weights are valid evaluations, but best_state has no corresponding optimizer or RNG.
    separate,_,_,_=run.setup('graft',seed)
    for state in (early,original):
        step=state['progress']['step']
        if step==2000:
            separate.load_state_dict(state['model']);observe(separate,step,'direct archived weights')
        best=int(state['progress']['best_step'])
        if best not in (2000,20000):
            separate.load_state_dict(state['progress']['best_state']);observe(separate,best,'direct archived validation-best weights')
    model,opt,rng,recipe=adam.setup(original,opts,run)
    for step in range(20000,21001):
        if step%500==0:
            state=run.base.rng_state(rng)
            observe(model,step,'direct archived weights' if step==20000 else 'verified 20k continuation replay')
            run.base.restore_rng(state,rng)
        if step<21000:run.previous.update(model,opt,rng,data['train'],step,recipe,frozen.SCHEDULE)


if __name__=='__main__':main()
