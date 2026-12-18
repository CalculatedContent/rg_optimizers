"""Plot seed intervals for the validation-selected Shakespeare panel."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "results" / "adamw_intervals.csv")
d = d[d.window.eq("paper_validation")].copy()
methods = ["Thamm_MLE", "Slope_MP", "Silverstein"]
roles = ["K", "Q"]
labels = {"Thamm_MLE": "WWFit MLE", "Slope_MP": "Slope-MP", "Silverstein": "Silverstein"}
colors = {"Thamm_MLE": "#c25528", "Slope_MP": "#007d77", "Silverstein": "#8051a0"}

fig, ax = plt.subplots(figsize=(10.7, 5.1))
for j, method in enumerate(methods):
    q = d[d.method.eq(method)].set_index("role").loc[roles]
    x = np.arange(len(roles)) + (j - 1) * 0.23
    ax.errorbar(x, q["mean"], yerr=q["half_width_95"], fmt="o", ms=8,
                capsize=4, lw=2, color=colors[method], label=labels[method])
ax.axhline(2, color="#5b6e7e", lw=1.2, ls="--")
ax.set_xticks(np.arange(2), ["Keys", "Queries"])
ax.set_ylabel("Mean fitted exponent across seed means")
ax.set_title("AdamW validation checkpoints put Slope-MP and Silverstein near two", loc="left", weight="bold", fontsize=16)
ax.text(0, 1.025, "Five seeds; bars show 95% Student-t intervals", transform=ax.transAxes,
        color="#465d70", fontsize=10)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="y", color="#d2dfe5")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
fig.subplots_adjust(left=.11, right=.98, top=.80, bottom=.23)
fig.savefig(HERE / "results" / "adamw_intervals.png", dpi=180)
