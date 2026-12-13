"""Aggregate both LR arms without dropping unfavorable or incomplete runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    records, histories, runs = [], [], []
    for config in sorted(a.input.rglob("config.json")):
        path = config.parent
        c = json.loads(config.read_text())
        seed, lr = c["seed"], c["lr"]
        status = path / "training_status.json"
        st = json.loads(status.read_text()) if status.exists() else {}
        trajectory = path / "trajectory.csv"
        if trajectory.exists():
            t = pd.read_csv(trajectory)
            t["seed"], t["lr"] = seed, lr
            histories.append(t)
        metrics = path / "checkpoint_metrics.csv"
        m = pd.read_csv(metrics) if metrics.exists() else pd.DataFrame()
        analysis = path / "analysis_status.json"
        ast = json.loads(analysis.read_text()) if analysis.exists() else None
        runs.append(dict(seed=seed, lr=lr, init_sha256=c["init_sha256"],
                         reason=st.get("reason", "incomplete"),
                         first_positive_epoch=st.get("first_positive_epoch"),
                         last_finite_epoch=st.get("last_finite_epoch"),
                         analysis_complete=ast is not None and not ast["failures"]))
        for role, epoch in st.get("checkpoints", {}).items():
            f = path / (role + "_robustness.csv")
            if not f.exists():
                continue
            r = pd.read_csv(f)
            r["seed"], r["lr"] = seed, lr
            if not m.empty:
                r = r.merge(m, on=["checkpoint", "epoch"], how="left")
            alpha = path / (role + "_alpha.csv")
            if alpha.exists():
                al = pd.read_csv(alpha)
                cols = [c for c in ["layer", "alpha", "status", "D", "num_pl_spikes"]
                        if c in al]
                r = r.merge(al[cols], on="layer", how="left")
            records.append(r)
    run_table = pd.DataFrame(runs, columns=["seed","lr","init_sha256","reason",
                    "first_positive_epoch","last_finite_epoch","analysis_complete"])
    planned = pd.DataFrame([(s, lr) for s in range(1,6) for lr in (0.16,0.32)],
                           columns=["seed","lr"])
    run_table = planned.merge(run_table, on=["seed","lr"], how="left", validate="one_to_one")
    run_table.to_csv(a.output / "run_status.csv", index=False)
    if histories:
        tr = pd.concat(histories, ignore_index=True)
        tr.to_csv(a.output / "trajectories.csv", index=False)
        fig, ax = plt.subplots(figsize=(9,5))
        for (seed, lr), t in tr.groupby(["seed","lr"]):
            if "screen_traps" in t:
                ax.plot(t.epoch,t.screen_traps, label=f"{lr:g}, seed {seed}",
                        ls="-" if lr == .32 else "--")
        ax.set(xlabel="Epoch", ylabel="FC1 screen trap count")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(a.output / "fc1_trajectories.png", dpi=160)
        plt.close(fig)
    if not records:
        print("No completed checkpoint analyses. See run_status.csv.")
        return
    allrows = pd.concat(records, ignore_index=True)
    allrows.to_csv(a.output / "all_checkpoint_layers.csv", index=False)
    # Each seed is a matched comparison; do not treat two permutation runs as
    # independent training replicates. Retain all three endpoint layers.
    best = allrows.loc[allrows.checkpoint == "best"].copy()
    init = allrows.loc[allrows.checkpoint == "initial",
          ["seed","lr","layer","n_traps_1","n_traps_2","n_matched"]]
    init = init.rename(columns={c:"initial_"+c for c in ["n_traps_1","n_traps_2","n_matched"]})
    best = best.merge(init, on=["seed","lr","layer"], how="left", validate="one_to_one")
    best["newly_recurrent_count"] = best.n_matched - best.initial_n_matched
    best.to_csv(a.output / "best_layers.csv", index=False)
    pair = best.loc[best.layer == "FC1"].copy()
    cols = ["n_traps_1","n_traps_2","n_matched","reproducibility",
            "mean_matched_overlap","initial_n_matched","newly_recurrent_count"]
    cols += [c for c in ["train_accuracy","test_accuracy","alpha"] if c in pair]
    low = pair.loc[pair.lr == .16, ["seed"]+cols].set_index("seed")
    high = pair.loc[pair.lr == .32, ["seed"]+cols].set_index("seed")
    paired = low.add_suffix("_16x").join(high.add_suffix("_32x"), how="outer")
    for c in cols:
        paired[c+"_delta"] = paired[c+"_32x"]-paired[c+"_16x"]
    init_hash = run_table.pivot(index="seed", columns="lr", values="init_sha256")
    if .16 in init_hash and .32 in init_hash:
        paired["matched_initialization"] = init_hash[.16].notna() & (init_hash[.16] == init_hash[.32])
    paired.to_csv(a.output / "paired_FC1.csv")
    print(paired.to_string())
    # 'Newly recurrent' above is a count change, not identity tracking across
    # epochs; identity is evaluated across permutations of each checkpoint.
    if not pair.empty:
        fig, ax = plt.subplots(figsize=(7,4.5))
        for seed, t in pair.groupby("seed"):
            ax.plot(t.sort_values("lr").lr, t.sort_values("lr").n_matched,
                    marker="o", label=f"seed {seed}")
        ax.set(xlabel="Learning rate", ylabel="FC1 matched traps at best loss",
               xticks=[.16,.32])
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.output / "paired_FC1_matches.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
