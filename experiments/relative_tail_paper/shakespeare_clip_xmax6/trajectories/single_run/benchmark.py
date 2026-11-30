"""Reproduce the run-level Shakespeare comparison from the supplied raw fit history."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
history = pd.read_csv(HERE / "raw_layer_history.csv.gz")
results = []
for (arm, seed), rows in history.groupby(["arm", "seed"]):
    panel = rows.pivot(index="step", columns="layer", values="alpha")
    if panel.shape != (201, 18) or panel.isna().any().any() or list(panel.index) != list(range(0, 100001, 500)):
        raise ValueError("Incomplete checkpoint or matrix panel")
    count = (panel > 6).sum(axis=1)
    minimum = 33000 if arm == "sgdm" else 20000
    windows = {
        "20k_to_100k": count.loc[20000:100000],
        "20k_to_60k": count.loc[20000:60000],
        "after_60k": count.loc[60500:100000],
        "by_minimum": count.loc[:minimum],
        "five_snapshots": count.loc[[20000, 40000, 60000, 80000, 100000]],
    }
    for window, values in windows.items():
        n_high = int((values >= 2).sum())
        results.append(dict(arm=arm, seed=seed, window=window, checkpoints=len(values),
                            qualifying=n_high, fraction=n_high/len(values),
                            inspect_for_clipping=2*n_high>len(values)))
pd.DataFrame(results).to_csv(HERE/"run_results.csv", index=False, float_format="%.9f")
