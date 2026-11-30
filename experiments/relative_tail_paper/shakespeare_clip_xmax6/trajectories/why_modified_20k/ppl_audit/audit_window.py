"""Compare original and replayed early losses with the original long-window results."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("early",type=Path,help="Shakespeare results folder with original_seeds.csv and replay_seeds.csv")
    p.add_argument("late",type=Path,help="AdamW results folder with seed_trajectories.csv")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    original=pd.read_csv(args.early/"original_seeds.csv")
    replay=pd.read_csv(args.early/"replay_seeds.csv")
    late=pd.read_csv(args.late/"seed_trajectories.csv")
    rows=[]
    for label,arm in [("Modified AdamW","modified"),("AdamW","native")]:
        src=original[original.optimizer==label]; rep=replay[replay.optimizer==label]; continuation=late[late.arm==arm]
        op=src.pivot(index="seed",columns="step",values="test_ppl")
        assert sorted(op.columns[op.notna().sum()==5])==[2000,20000]
        val_steps=src.groupby("step").validation_ppl.mean()
        beststep=val_steps.idxmin()
        longstep=continuation.groupby("step").test_ppl.mean().idxmin()
        replaystep=rep.groupby("step").test_ppl.mean().idxmin()
        for seed in range(1340,1345):
            old=src[src.seed==seed].set_index("step"); new=continuation[continuation.seed==seed].set_index("step")
            replayed=rep[rep.seed==seed].set_index("step")
            assert replayed.origin.nunique()==1 and abs(old.loc[20000].test_ppl - new.loc[20000].test_ppl)<1e-6
            early_min=old.validation_ppl.idxmin()
            late_min=new.test_ppl.idxmin()
            rows.append(dict(arm=arm,seed=seed,original_group_val_min_step=beststep,original_group_val_min_ppl=old.loc[beststep].validation_ppl,
                             original_val20_ppl=old.loc[20000].validation_ppl,original_individual_pre20k_val_min_step=early_min,
                             original_test_ppl_val_selected=old.loc[early_min].test_ppl,original_test20_ppl=new.loc[20000].test_ppl,
                             original_test100k_ppl=new.loc[100000].test_ppl,original_long_group_min_step=longstep,
                             original_long_individual_test_min_step=late_min,original_long_individual_test_min_ppl=new.loc[late_min].test_ppl,
                             replay_status=replayed.origin.iat[0],replay_group_test_min_step=replaystep,
                             replay_test_at_group_min_ppl=replayed.loc[replaystep].test_ppl,replay_test20_ppl=replayed.loc[20000].test_ppl))
    pd.DataFrame(rows).to_csv(args.output,index=False,float_format="%.10g")


if __name__=="__main__":
    main()
