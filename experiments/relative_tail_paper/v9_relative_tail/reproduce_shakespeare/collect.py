"""Assemble the compact paper inputs from the published relative-tail experiment folders."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def main(study,out):
    out.mkdir(parents=True,exist_ok=True)
    traj=study/"shakespeare_clip_xmax6/trajectories"
    raw=pd.read_csv(study/"shakespeare/data/original_fits.csv.gz").query("optimizer=='SGDM' and step>=20000").copy()
    raw=raw.assign(arm="sgdm",mode="off",actual_removed=0).rename(columns={"k":"k_retained"})
    archive=pd.read_csv(traj/"layer_fits.csv")
    archive=archive[((archive.arm=="sgdm")&(archive.step==33000)&(archive['mode']=="strict_six"))
                    |((archive.arm=="native")&(archive.step==20000))
                    |((archive.arm=="modified")&((archive.step==20000)|(archive['mode']=="strict_six")))]
    nearby=pd.read_csv(traj/"why_modified_20k/time/nearby_layer_fits.csv.gz")
    nearby=nearby[(nearby.arm=="modified") & nearby.step.isin([20500,21000]) & (nearby['mode']=="strict_six")]
    cols=["arm","seed","step","layer","mode","N","k_retained","D","alpha","actual_removed"]
    data=pd.concat([df[cols] for df in (raw,archive,nearby)],ignore_index=True).sort_values(cols[:5])
    assert not data[cols[:5]].duplicated().any()
    data.to_csv(out/"layer_fits.csv.gz",index=False,float_format="%.12g",compression={"method":"gzip","mtime":0})
    metrics=pd.read_csv(study/"shakespeare_long_adamw/results/seed_trajectories.csv")
    assert (metrics.groupby(["arm","seed"]).size()==161).all()
    np.testing.assert_allclose(np.exp(metrics.test_loss),metrics.test_ppl,rtol=2e-11)
    metrics[["arm","seed","step","test_loss","alpha"]].rename(columns={"alpha":"original_weighted_alpha"}).to_csv(
        out/"evaluations.csv.gz",index=False,float_format="%.12g",compression={"method":"gzip","mtime":0})

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("study",type=Path,help="experiments/relative_tail_paper in the archived repository")
    cli.add_argument("output",type=Path,nargs="?",default=Path(__file__).resolve().parent/"data")
    args=cli.parse_args();main(args.study,args.output)
