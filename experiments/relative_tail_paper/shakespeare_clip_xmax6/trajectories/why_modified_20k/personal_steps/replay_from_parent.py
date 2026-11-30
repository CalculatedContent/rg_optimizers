"""Replay a saved modified AdamW run as far as its own long-window test-PPL minimum."""
import os
for env in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[env] = "1"
os.environ["SHORT_GPT_DEVICE"] = "cpu"
import argparse
from pathlib import Path
import sys
import json
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent


def main(opts):
    seed = opts.seed
    code = opts.experiment.resolve()
    analysis = opts.results.resolve() if opts.results else code/"results"
    prior = opts.sgdm_experiment.resolve() if opts.sgdm_experiment else code.parent/"2026-11-28_sgdm_100k"
    adapter_dir = HERE
    sys.path[:0] = [str(code), str(prior), str(adapter_dir)]
    import continue_adam as adam
    import continue_run as frozen
    from adapter import eigenvalues_from_matrix, fit_spectrum
    target_rows = pd.read_csv(analysis / "analysis/seed_trajectories.csv").query("arm == 'modified' and seed == @seed and step >= 20000")
    goal = target_rows.loc[target_rows.test_ppl.idxmin()]
    step_end = int(goal.step)
    reference = pd.read_csv(analysis / f"runs/modified/seed_{seed}/per_matrix.csv").query("step == @step_end").set_index("layer")
    specs = json.loads((code/"parent_sources.json").read_text())
    if not isinstance(specs, list): specs=specs["parents"]
    identity = next(s for s in specs if s["arm"] == "modified" and s["seed"] == seed)
    parent = opts.parent_archive.resolve()
    args = SimpleNamespace(arm="modified", seed=seed, parent=parent)
    frozen.launcher.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run = frozen.run
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    run.RATIO = 400.0
    ck = adam.load_parent(args, identity, torch)
    data = run.base.load_data(frozen.SOURCE/"data/input.txt")
    model, opt, rng, recipe = adam.setup(ck,args,run)
    out = opts.out/f"seed_{seed}"
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for step in range(20000,step_end):
        run.previous.update(model,opt,rng,data["train"],step,recipe,frozen.SCHEDULE)
        if (step+1) % 500 == 0:
            print(seed,step+1,round(time.monotonic()-start,1),flush=True)
    test = run.base.full_eval(model,data['test'])
    validation = run.base.full_eval(model,data['validation'])
    fits=[];spectra={}
    for layer,w in model.named_parameters():
        if w.ndim != 2: continue
        old=reference.loc[layer]
        values=eigenvalues_from_matrix(w)
        spectra[layer]=values
        raw,_,strict=fit_spectrum(values)
        for fit in [raw,strict]:
            fits.append(dict(arm="modified",seed=seed,step=step_end,layer=layer,origin="20k continuation replay",
                             archived_alpha=old.alpha,archived_D=old.D,archived_k=old.k,archived_N=old.N,
                             delta_untrimmed_alpha=raw['alpha']-old.alpha,delta_untrimmed_D=raw["D"]-old.D,**fit))
    assert len(spectra)==18 and len(reference)==18
    np.savez_compressed(out/f"modified_{seed}_{step_end}.npz",**spectra)
    pd.DataFrame(fits).to_csv(out/"fits.csv",index=False,float_format="%.12g")
    test_loss=test["loss_nats_per_character"]
    val_loss=validation["loss_nats_per_character"]
    pd.DataFrame([dict(arm="modified",seed=seed,step=step_end,origin="20k continuation replay",
        test_loss=test_loss, test_ppl=np.exp(test_loss),validation_loss=val_loss,validation_ppl=np.exp(val_loss),
        test_targets=test['evaluated_targets'],validation_targets=validation['evaluated_targets'])]).to_csv(out/"evaluations.csv",index=False,float_format="%.12g")
    print("DONE",seed,step_end,'max layer alpha error',max(abs(f["delta_untrimmed_alpha"]) for f in fits),
          'loss error',test_loss-goal.test_loss,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("--experiment", type=Path, required=True, help="Pinned 2026-11-30_adamw_long100k directory in rg_optimizers")
    p.add_argument("--parent-archive", type=Path, required=True, help="This seed's modified AdamW 20k checkpoints.zip")
    p.add_argument("--sgdm-experiment", type=Path, help="Pinned 2026-11-28_sgdm_100k directory (default: sibling of --experiment)")
    p.add_argument("--results", type=Path, help="Original source result directory (default: EXPERIMENT/results)")
    p.add_argument("--out", type=Path, default=Path("replayed_checkpoints"))
    main(p.parse_args())
