"""Plot matched cutoff diagnostics for the eight primary estimators."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "out" / "matched.csv")
order = ["MLE_native", "Slope_native", "WW_default", "WW_AD", "WW_drop2", "WW_dyadic"]
names = ["MLE", "Slope-MP", "Silverstein\ndefault", "Silverstein\nfull AD", "Silverstein\nfour windows", "Silverstein\nsix windows"]
d = d.set_index("method").loc[order]
colors = ["#c25528", "#007d77", "#8051a0", "#6a70b6", "#395f9f", "#275ab8"]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
panels = [
    ("alpha", "Median fitted exponent", 2.0),
    ("cond_KS", "Median conditional KS", None),
    ("alpha_logccdf_rmse", "Median log-CCDF RMSE", None),
]
x = np.arange(len(order))
for ax, (field, title, ref) in zip(axes, panels):
    ax.bar(x, d[field], color=colors)
    if ref is not None:
        ax.axhline(ref, color="#5b6e7e", ls="--", lw=1.1)
    ax.set_title(title, loc="left", fontsize=11, weight="bold")
    ax.set_xticks(x, names, rotation=50, ha="right", fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#d2dfe5")
    ax.set_axisbelow(True)
fig.suptitle("The cutoff changes the answer and the quality check", x=.06, ha="left", fontsize=17, weight="bold")
fig.text(.06, .90, "319 K/Q matrices eligible under all eight primary fits; each method uses its own threshold", color="#465d70", fontsize=10)
fig.subplots_adjust(left=.06, right=.99, top=.79, bottom=.34, wspace=.26)
fig.savefig(HERE / "out" / "matched.png", dpi=180)
