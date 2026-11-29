"""Draw layer-resolved Muon trajectories from the archived three-seed summaries."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STYLES = [("fc1", "#a83400", "-"), ("fc2", "#d56600", "--"),
          ("fc3", "#81551d", ":")]


def plot():
    data = pd.read_csv(ROOT / "inputs" / "muon30_seed_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
    for ax, metric, ylabel, reference in zip(
            axes, ("alpha", "ERG_gap"), (r"Layer $\alpha$", "ERG gap (eigenvalues)"), (2, 0)):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8dfe5", linewidth=0.6)
        ax.axhline(reference, color="#687a87", linestyle=(0, (1.2, 2)), linewidth=0.85)
        for layer, color, style in STYLES:
            rows = data.loc[(data.metric == metric) & (data.layer == layer)].sort_values("epoch")
            epoch, mean, sem = [rows[col].to_numpy() for col in ("epoch", "mean", "sem")]
            ax.fill_between(epoch, mean - sem, mean + sem, color=color, alpha=0.13, linewidth=0)
            ax.plot(epoch, mean, color=color, linestyle=style, linewidth=1.55, label=layer.upper())
            marked = epoch % 5 == 0
            ax.errorbar(epoch[marked], mean[marked], yerr=sem[marked], fmt="none", color=color,
                        linewidth=0.75, capsize=2, capthick=0.75, zorder=4)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(np.arange(0, 31, 5))
        ax.set_xlim(-0.4, 30.4)
        ax.set_ylim((-0.35, 29) if metric == "alpha" else (-10, 410))
        ax.tick_params(labelsize=8, length=2.5, width=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#82949e")
        ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=7.2,
                  labelspacing=0.08, handlelength=2, borderpad=0.08)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("figure18_muon_30." + ext), dpi=300,
                    metadata=({"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}
                              if ext == "pdf" else {"Creator": "Matplotlib"}))
    plt.close(fig)


if __name__ == "__main__":
    plot()
