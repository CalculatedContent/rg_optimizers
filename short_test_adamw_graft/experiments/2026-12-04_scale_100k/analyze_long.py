"""Aggregate the complete 100k history of one matched five-seed optimizer."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
FROZEN_ANALYSIS = ROOT.parent / "2026-12-04_adamh" / "analyze.py"
ARMS = {"kronh": "Kronecker PSGD + Hyperball", "muonh": "MuonH"}
SEEDS = tuple(range(1340, 1345))
STEPS = tuple(range(0, 100001, 500))
T95 = 2.7764451051977987


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_summary(rows, fields):
    """Every reported interval uses all five seeds, matching the 20k analysis."""
    if sorted(r["seed"] for r in rows) != list(SEEDS):
        raise ValueError("The checkpoint must contain one row for each matched seed")
    summary = {"n_seeds": len(SEEDS)}
    for field in fields:
        values = [row[field] for row in rows]
        if None in values:
            summary[field] = summary[field + "_ci95_half"] = None
        else:
            summary[field] = fmean(values)
            summary[field + "_ci95_half"] = T95 * stdev(values) / math.sqrt(len(SEEDS))
    return summary


def validated_history(path, arm, seed):
    result = json.loads(path.read_text())
    history = result["history"]
    if (result["completed"] is not True or result["arm"] != arm or result["seed"] != seed
            or tuple(r["step"] for r in history) != STEPS
            or result["endpoint"]["step"] != STEPS[-1]):
        raise ValueError(f"Incomplete or mismatched 100k experiment at {path}")
    best = min(history[1:], key=lambda row: row["validation_loss"])
    if result["validation_selected"]["step"] != best["step"]:
        raise ValueError(f"Unexpected validation-selected step at {path}")
    return history, best["step"]


def plot(arm, trajectory, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    fig, (trained, initial) = plt.subplots(2, figsize=(5.1, 7.45),
                                           gridspec_kw={"height_ratios": [3.25, 1]})
    fig.subplots_adjust(left=.16, right=.965, top=.77, bottom=.14, hspace=.74)
    fig.text(.105, .956, ARMS[arm], fontsize=16, fontweight="bold")
    fig.text(.105, .920, "Tiny Shakespeare  ·  100,000 updates  ·  five seeds", fontsize=10)
    norm = LogNorm(vmin=500, vmax=100000)
    cmap = plt.get_cmap("viridis")
    cax = fig.add_axes([.16, .852, .78, .012])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    bar.set_ticks([500, 2000, 10000, 40000, 100000], labels=["500", "2k", "10k", "40k", "100k"])
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=8)
    bar.ax.set_title("Training update", loc="left", pad=4, fontsize=8.5)

    trained.axvline(2, ls="--", lw=.9, color="#9aa9ad")
    for ax in (trained, initial):
        ax.grid(axis="y", lw=.55, alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Test perplexity", fontsize=9.5)
        ax.set_xlabel("k/M-weighted mean layer α", fontsize=9.5)
    initial.set_title("Initialization (step 0)", fontsize=10, fontweight="bold", loc="left")
    initial.yaxis.set_major_locator(MaxNLocator(3))
    valid = [row for row in trajectory if row["alpha_k_over_M"] is not None]
    for row in valid:
        step = row["step"]
        ax = trained if step else initial
        color = cmap(norm(step)) if step else "#284252"
        ax.errorbar(row["alpha_k_over_M"], row["test_ppl"],
                    xerr=row["alpha_k_over_M_ci95_half"], yerr=row["test_ppl_ci95_half"],
                    fmt="none", lw=.55, alpha=.32 if step else .9, ecolor=color, capsize=.6)
    for ax, group in ((initial, [r for r in valid if not r["step"]]),
                      (trained, [r for r in valid if r["step"]])):
        if group:
            ax.scatter([r["alpha_k_over_M"] for r in group], [r["test_ppl"] for r in group],
                       c=[cmap(norm(r["step"])) if r["step"] else "#284252" for r in group],
                       s=10, edgecolors="none", zorder=3)
        else:
            ax.text(.5, .5, "Incomplete spectral fits", ha="center", va="center", transform=ax.transAxes)
    best = min(trajectory[1:], key=lambda row: row["validation_ppl"])
    if best["alpha_k_over_M"] is not None:
        trained.scatter(best["alpha_k_over_M"], best["test_ppl"], facecolor="white", edgecolor="#243e50",
                        s=37, marker="D", linewidth=1.1, zorder=4)
    fig.text(.105, .056, "Bars show pointwise 95% t intervals across seeds.", fontsize=8.7)
    fig.text(.105, .032, "Diamond marks the minimum mean validation perplexity.", fontsize=8.7)
    fig.savefig(out / "alpha_vs_test_perplexity.png", dpi=210)
    fig.savefig(out / "alpha_vs_test_perplexity.pdf")
    plt.close(fig)


def analyze(arm):
    spec = importlib.util.spec_from_file_location("adamh_analysis", FROZEN_ANALYSIS)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    by_step = {step: [] for step in STEPS}
    measurements, layers, selected = [], [], []
    for seed in SEEDS:
        path = ROOT / "runs" / arm / f"seed_{seed}" / "result.json"
        history, best_step = validated_history(path, arm, seed)
        for row in history:
            step = row["step"]
            if any(row[split]["evaluated_targets"] != 55769 for split in ("validation", "test")):
                raise ValueError(f"Held-out split changed at {seed}, {step}")
            spectral, matrices = frozen.spectrum_rows(seed, step, row["alpha"])
            for raw, layer in zip(row["alpha"]["matrices"], matrices):
                fit = raw["fits"][0] if raw["fits"] else {}
                if layer["valid"] and layer["N"] != fit["M"]:
                    raise ValueError(f"Spectral count differs from M at {seed}, {step}")
                layers.append(dict(arm=arm, seed=seed, step=step, matrix=layer["matrix"],
                                   alpha=layer["alpha"], k=layer["k"], M=fit.get("M"), N=fit.get("N"),
                                   D=layer["D"], valid=layer["valid"], status=layer["status"],
                                   xmin=layer["xmin"], xmax=layer["xmax"]))
            point = dict(arm=arm, seed=seed, step=step, alpha_k_over_M=spectral["alpha_k_over_n"],
                         **frozen.split_scores(row), valid_matrices=spectral["valid_fits"])
            by_step[step].append(point)
            measurements.append(point)
            if step == best_step:
                selected.append(point)
    fields = ("alpha_k_over_M", *frozen.METRICS)
    trajectory = [dict(arm=arm, step=step, **seed_summary(rows, fields)) for step, rows in by_step.items()]
    status = dict(arm=arm, step_grid=STEPS, seeds=SEEDS, n_seed_checkpoints=len(measurements),
                  n_matrix_records=len(layers), interval="Pointwise two-sided Student t, df=4",
                  alpha="Arithmetic mean weighted by k/M across 18 matrices, then equal weights across five seeds",
                  incomplete_spectra=sum(row["valid_matrices"] != 18 for row in measurements),
                  observed_test_minimum=min(trajectory, key=lambda row: row["test_ppl"]),
                  minimum_mean_validation=min(trajectory[1:], key=lambda row: row["validation_ppl"]),
                  validation_selected_per_seed=seed_summary(selected, fields),
                  endpoint=trajectory[-1], matched_20k=trajectory[STEPS.index(20000)])
    out = ROOT / "analysis" / arm
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("per_seed", measurements), ("trajectory", trajectory),
                       ("per_matrix", layers), ("validation_selected", selected)]:
        write_csv(out / f"{name}.csv", rows)
    (out / "summary.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    plot(arm, trajectory, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    analyze(parser.parse_args().arm)
