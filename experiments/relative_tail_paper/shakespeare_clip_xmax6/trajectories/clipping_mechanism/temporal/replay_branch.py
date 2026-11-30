"""Repeat the original 1,500 SGDM updates for Shakespeare seed 1342, preserving its starting state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[n]="1"
os.environ["SHORT_GPT_DEVICE"]="cpu"
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
QKV="transformer.h.0.attn.c_attn.weight"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=HERE/"replay/source")
    p.add_argument("--manifest",type=Path,default=HERE/"parent_manifest.json")
    p.add_argument("--cache",type=Path,default=HERE/"replay/cache")
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.source.resolve()/"2026-11-28_sgdm_100k"))
    import continue_run as frozen
    filename=args.cache/"seed_1342_checkpoints.zip"
    if not filename.is_file(): raise FileNotFoundError("Supply the original 20k parent archive locally")
    frozen.launcher.verify()
    run=frozen.run;torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run.runtime.DEVICE="cpu";run.runtime.initialize()
    cp=frozen.parent_checkpoint(1342,args.cache,json.loads(args.manifest.read_text()))
    data=run.base.load_data(frozen.SOURCE/"data/input.txt")
    model,opt,rng,recipe=frozen.setup_from(cp,1342)
    hist=[];sampled={};start=time.monotonic()
    for step in range(20000,21501):
        if step%50==0:
            sampled[str(step)]=dict(model.named_parameters())[QKV].detach().cpu().numpy().copy()
        if step%500==0:
            matrices={k:w.detach().cpu().numpy() for k,w in model.named_parameters() if w.ndim==2}
            assert len(matrices)==18
            np.savez_compressed(args.out/f"matrices_{step}.npz",**matrices)
            snapshot=run.base.rng_state(rng);mode=model.training
            t=run.base.full_eval(model,data['test']);v=run.base.full_eval(model,data['validation'])
            run.base.restore_rng(snapshot,rng);model.train(mode)
            record=dict(step=step,test_loss=t['loss_nats_per_character'],validation_loss=v['loss_nats_per_character'],
                        elapsed_seconds=time.monotonic()-start)
            hist.append(record);(args.out/"metrics.json").write_text(json.dumps(hist,indent=2)+'\n');print(record,flush=True)
        if step<21500:
            run.previous.update(model,opt,rng,data["train"],step,recipe,frozen.SCHEDULE)
    np.savez_compressed(args.out/"qkv_weights_50.npz",**sampled)
    print("Finished frozen training replay",flush=True)


if __name__=="__main__":main()
