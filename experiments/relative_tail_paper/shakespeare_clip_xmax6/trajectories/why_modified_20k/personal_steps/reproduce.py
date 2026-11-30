"""Select each seed's test-PPL minimum and refit strict alpha from its complete spectra."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
for n in ["MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[n]="1"
import numpy as np
import pandas as pd
from adapter import fit_spectrum

HERE=Path(__file__).resolve().parent


def main(src,out):
    grid=pd.read_csv(src/"inputs/selection_grid.csv.gz").sort_values(["seed","step"])
    assert grid.seed.nunique()==5
    assert all(list(g.step)==list(range(20000,100001,500)) for _,g in grid.groupby("seed"))
    selected=grid.loc[grid.groupby("seed",sort=True).test_ppl.idxmin()].set_index("seed")
    baseline=pd.read_csv(src/"inputs/baseline_20k.csv").set_index("seed")
    checks=pd.read_csv(src/"inputs/replay_evaluations.csv").set_index(["seed","step"])
    layer_refs=pd.read_csv(src/"inputs/original_layers.csv.gz").set_index(["seed","step","layer"])
    manifest=json.loads((src/"inputs/spectra_sha256.json").read_text())
    results=[]; layers=[]
    for seed,original in selected.iterrows():
        step=int(original.step)
        row=checks.loc[(seed,step)]
        old=baseline.loc[seed]
        file=src/"spectra"/f"modified_{seed}_{step}.npz"
        assert sha256(file.read_bytes()).hexdigest()==manifest[file.name]
        matrix=[]
        with np.load(file,allow_pickle=False) as pack:
            assert len(pack)==18
            for layer,eigenvalues in pack.items():
                raw,_,strict=fit_spectrum(eigenvalues)
                ref=layer_refs.loc[(seed,step,layer)]
                matrix.append(dict(seed=seed,step=step,layer=layer,N=strict["N"],alpha=strict["alpha"],
                    k_retained=strict["k_retained"],D=strict["D"],weight=(strict["k_retained"]/strict["N"])/(strict["D"]+.02),
                    removed=strict["actual_removed"],raw_alpha=raw["alpha"],raw_k=raw["k_retained"],raw_D=raw["D"],
                    raw_weight=(raw["k_retained"]/raw["N"])/(raw["D"]+.02),delta_untrimmed_alpha=raw["alpha"]-ref.alpha,
                    delta_untrimmed_D=raw["D"]-ref.D,raw_k_match=raw["k_retained"]==int(ref.k),N_match=strict["N"]==int(ref.N)))
        m=pd.DataFrame(matrix)
        layers.extend(matrix)
        a=np.average(m.alpha,weights=m.weight)
        r=np.average(m.raw_alpha,weights=m.raw_weight)
        results.append(dict(seed=seed,selected_step=step,test_ppl=original.test_ppl,test_ppl20k=old.test_ppl,
            delta_test_ppl=original.test_ppl-old.test_ppl,original_raw_alpha=original.alpha,replay_raw_alpha=r,
            strict_alpha=a,strict_alpha20k=old.strict_alpha,delta_strict_alpha=a-old.strict_alpha,
            delta_abs_alpha_minus_two=abs(a-2)-abs(old.strict_alpha-2),layer_count=len(m),clipped_matrices=int((m.removed>0).sum()),
            removed_eigenvalues=int(m.removed.sum()),max_abs_raw_layer_alpha_delta=m.delta_untrimmed_alpha.abs().max(),
            max_abs_raw_layer_D_delta=m.delta_untrimmed_D.abs().max(),mismatch_raw_k=int((~m.raw_k_match).sum()),
            mismatch_N=int((~m.N_match).sum()),test_loss_delta=row.test_loss-original.test_loss,
            validation_loss_delta=row.validation_loss-original.validation_loss))
    out.mkdir(exist_ok=True,parents=True)
    endpoints=pd.DataFrame(results)
    assert endpoints[["mismatch_raw_k","mismatch_N"]].eq(0).all().all()
    assert endpoints.max_abs_raw_layer_alpha_delta.max() < 1e-3
    assert endpoints.max_abs_raw_layer_D_delta.max() < 1e-4
    assert endpoints[["test_loss_delta","validation_loss_delta"]].abs().max().max() < 2e-6
    endpoints.to_csv(out/"personal_minima.csv",index=False,float_format="%.12g")
    pd.DataFrame(layers).to_csv(out/"matrix_results.csv.gz",index=False,float_format="%.12g")
    metrics=["strict_alpha","test_ppl","strict_alpha20k","test_ppl20k","delta_strict_alpha","delta_test_ppl","delta_abs_alpha_minus_two"]
    s=endpoints[metrics].agg(["mean","sem","min","max"]).transpose()
    s.index.name="outcome"
    s.columns=["mean","seed_sem","minimum_seed","maximum_seed"]
    s.to_csv(out/"summary.csv",float_format="%.12g")
    print(endpoints[["seed","selected_step","strict_alpha","strict_alpha20k","test_ppl"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=HERE)
    p.add_argument("--out",type=Path,default=HERE)
    opts=p.parse_args();main(opts.input,opts.out)
