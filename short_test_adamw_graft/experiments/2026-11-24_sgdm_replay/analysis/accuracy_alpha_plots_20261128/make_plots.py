#!/usr/bin/env python3
"""Reproduce the SGDM Shakespeare figures from immutable archived measurements.

This script performs no optimization and starts no training. It downloads five
small JSON records unless --source-root points to the existing paper source.
The separately saved evaluation results supply full training accuracy at 2k.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
REPO = "CalculatedContent/rg_optimizers"
COMMIT = "23ba932c01d63653985c28ef9df5ef3804ee4297"
EXP = "short_test_adamw_graft/experiments/2026-11-24_sgdm_replay"
SEEDS = list(range(1340, 1345))
BATCH, CONTEXT, TRAIN_TARGETS = 12, 64, 1003853
TARGETS_PER_UPDATE = BATCH * CONTEXT
EXPECTED_BLOBS = {
    1340: "72275689247a54d4f3b40ccdfe0f46c4f0d8c506",
    1341: "9b93d0fd17c104602e62427518021c437f097066",
    1342: "d2293fc626f9143dd8cc307626dcc21cc87d11a9",
    1343: "890ad00ee04fcbcf294878603c82373b71b1f779",
    1344: "575d18989b98862d98e971805a664efcbeedd357",
}
BLUE, ORANGE, INK = "#18497A", "#BA6126", "#243447"


def git_blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def weighted_alpha(record):
    matrices = record["alpha"]["matrices"]
    assert len(matrices) == 18
    names = [m["matrix"] for m in matrices]
    assert len(set(names)) == 18 and "lm_head.weight" not in names
    values, weights = [], []
    for matrix in matrices:
        assert len(matrix["fits"]) == 1
        fit = matrix["fits"][0]
        assert fit["status"] == "success"
        a, d, n = fit["alpha"], fit["D"], fit["num_pl_spikes"]
        assert math.isfinite(a) and math.isfinite(d) and d >= 0 and n > 0
        values.append(a)
        weights.append(math.sqrt(n) / (d + 0.02))
    return float(np.average(values, weights=weights))


def stats(values):
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=1))
    return dict(n=len(values), mean=float(values.mean()), sample_sd=sd,
                ci95_half=float(t.ppf(.975, len(values)-1)*sd/math.sqrt(len(values))))


def read_sources(source_root):
    records, provenance = {}, []
    for seed in SEEDS:
        rel = f"runs/seed_{seed}/sgdm/seed_{seed}/result.json"
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{EXP}/{rel}"
        if source_root:
            raw = (source_root / "data/raw/sgdm" / rel).read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=90) as response:
                raw = response.read()
        assert git_blob_sha(raw) == EXPECTED_BLOBS[seed], seed
        data = json.loads(raw)
        assert data["completed"] and data["seed"] == seed
        assert len(data["history"]) == 41 and data["endpoint"]["step"] == 20000
        records[seed] = data
        provenance.append(dict(seed=seed, url=url, git_blob_sha=EXPECTED_BLOBS[seed],
                               sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    return records, provenance


def save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 12, "axes.titlesize": 17,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9BA8B4", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "grid.color": "#DDE4EB", "grid.linewidth": .65,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def save_figure(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def epoch_figure(rows, summary):
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    fig.subplots_adjust(left=.105, right=.965, bottom=.20, top=.75)
    fig.text(.105, .96, "SHAKESPEARE GPT  ·  SGD WITH MOMENTUM", fontsize=10,
             color=BLUE, weight="bold")
    fig.text(.105, .906, r"Average $\bar\alpha$ versus training epochs", fontsize=19,
             weight="bold")
    fig.text(.105, .861, "Five-seed mean with pointwise 95% Student-t confidence intervals",
             fontsize=11, color="#586878")
    for seed in SEEDS:
        rs = [r for r in rows if r["seed"] == seed]
        ax.plot([r["equivalent_epochs"] for r in rs], [r["alpha"] for r in rs],
                color=BLUE, alpha=.15, lw=.85, zorder=1)
    epochs = np.array([r["equivalent_epochs"] for r in summary])
    mean = np.array([r["alpha_mean"] for r in summary])
    ci = np.array([r["alpha_ci95_half"] for r in summary])
    ax.fill_between(epochs, mean-ci, mean+ci, color=BLUE, alpha=.17, lw=0, zorder=2)
    ax.plot(epochs, mean, color=BLUE, lw=2.2, marker="o", ms=2.4, zorder=3)
    ax.axhline(2, color=ORANGE, ls=(0, (5, 4)), lw=1.2, zorder=0)
    for step, offset in [(2000, (27, 43)), (20000, (-90, 43))]:
        r = next(r for r in summary if r["step"] == step)
        ax.scatter(r["equivalent_epochs"], r["alpha_mean"], s=44,
                   facecolor="white", edgecolor=BLUE, linewidth=1.6, zorder=5)
        label = f"{step:,} updates\n" + rf"$\bar\alpha={r['alpha_mean']:.3f}$"
        ax.annotate(label, (r["equivalent_epochs"], r["alpha_mean"]),
                    xytext=offset, textcoords="offset points", fontsize=10,
                    color=BLUE, arrowprops=dict(arrowstyle="-", color="#8799AA", lw=.8))
    ax.set(xlabel="Equivalent training epochs", ylabel=r"Confidence-weighted, tail-adjusted $\bar\alpha$",
           xlim=(-.12, 15.75), ylim=(1.65, 7.15))
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_yticks([2, 3, 4, 5, 6, 7])
    ax.grid(axis="y")
    top = ax.secondary_xaxis("top", functions=(lambda e: e*TRAIN_TARGETS/TARGETS_PER_UPDATE,
                                                lambda s: s*TARGETS_PER_UPDATE/TRAIN_TARGETS))
    top.set_xticks([0, 2000, 5000, 10000, 15000, 20000], ["0", "2k", "5k", "10k", "15k", "20k"])
    top.set_xlabel("Optimizer updates", labelpad=8, fontsize=10, color="#586878")
    top.tick_params(labelsize=9, colors="#586878")
    ax.legend(handles=[Line2D([0], [0], color=BLUE, lw=2.2, label="Five-seed mean"),
                       Patch(facecolor=BLUE, alpha=.17, label="95% CI across seeds"),
                       Line2D([0], [0], color=ORANGE, ls="--", lw=1.2, label=r"Reference: $\bar\alpha=2$")],
              loc="upper right", frameon=False, fontsize=9.5)
    fig.text(.105, .073, "Equivalent epochs = updates × 768 / 1,003,853 training targets.",
             fontsize=9.3, color="#586878")
    fig.text(.105, .037, "Windows are sampled with replacement; all 41 recorded measurements are shown.",
             fontsize=9.3, color="#586878")
    save_figure(fig, "SGDM_Shakespeare_Alpha_vs_Epochs")


def training_figure(rows):
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    fig.subplots_adjust(left=.115, right=.965, bottom=.20, top=.81)
    fig.text(.115, .96, "SHAKESPEARE GPT  ·  SGD WITH MOMENTUM", fontsize=10,
             color=BLUE, weight="bold")
    fig.text(.115, .906, r"Training accuracy versus average $\bar\alpha$", fontsize=19,
             weight="bold")
    fig.text(.115, .861, "Saved 2,000- and 20,000-update models · full training-split evaluation",
             fontsize=10.5, color="#586878")
    summaries = []
    for step, color, marker, offset in [(2000, BLUE, "o", (50, 35)),
                                       (20000, ORANGE, "D", (-120, 15))]:
        rs = [r for r in rows if r["step"] == step]
        assert len(rs) == 5
        alpha, accuracy = stats([r["alpha"] for r in rs]), stats([r["train_accuracy_percent"] for r in rs])
        ax.scatter([r["alpha"] for r in rs], [r["train_accuracy_percent"] for r in rs],
                   s=28, color=color, alpha=.38, marker=marker, edgecolors="none", zorder=2)
        ax.errorbar(alpha["mean"], accuracy["mean"], xerr=alpha["ci95_half"],
                    yerr=accuracy["ci95_half"], color=color, ecolor=color,
                    marker=marker, ms=8, capsize=4, elinewidth=1.8, lw=0, zorder=4)
        text = f"{step:,} updates\n{accuracy['mean']:.2f}% accuracy"
        ax.annotate(text, (alpha["mean"], accuracy["mean"]), xytext=offset,
                    textcoords="offset points", fontsize=10.5, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.8))
        summaries.append(dict(step=step, equivalent_epochs=step*TARGETS_PER_UPDATE/TRAIN_TARGETS,
                              alpha=alpha, train_accuracy_percent=accuracy))
    ax.axvline(2, color="#6B7A88", ls=(0, (5, 4)), lw=1.1, zorder=0)
    ax.text(2.008, .97, r"$\bar\alpha=2$", transform=ax.get_xaxis_transform(),
            va="top", color="#6B7A88", fontsize=10)
    ax.set(xlabel=r"Confidence-weighted, tail-adjusted model average $\bar\alpha$",
           ylabel="Training next-character accuracy (%)", xlim=(1.94, 2.48))
    ax.set_ylim(min(r["train_accuracy_percent"] for r in rows)-3,
                max(r["train_accuracy_percent"] for r in rows)+4)
    ax.grid(axis="y")
    ax.legend(handles=[Line2D([0], [0], color="#677A8D", marker="o", lw=0,
                             markersize=7, label="Large markers: five-seed means"),
                       Line2D([0], [0], color="#677A8D", marker="o", lw=0,
                             alpha=.4, markersize=4, label="Small markers: individual seeds")],
              loc="center right", frameon=False, fontsize=9.5)
    fig.text(.115, .073, "Horizontal and vertical bars: marginal 95% Student-t CIs across five seeds.",
             fontsize=9.1, color="#586878")
    fig.text(.115, .037, "Only measured checkpoint values are shown; no intermediate training accuracy is inferred.",
             fontsize=9.1, color="#586878")
    save_figure(fig, "SGDM_Shakespeare_Training_Accuracy_vs_Alpha")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--training-evaluations", type=Path,
                        help="Normalized JSON list with seed, step, train_accuracy_percent, provenance")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    records, provenance = read_sources(args.source_root)
    rows = []
    for seed, data in records.items():
        for h in data["history"]:
            rows.append(dict(seed=seed, step=h["step"],
                             equivalent_epochs=h["step"]*TARGETS_PER_UPDATE/TRAIN_TARGETS,
                             alpha=weighted_alpha(h),
                             validation_accuracy_percent=100*h["validation"]["next_character_accuracy"]))
    summary = []
    for step in range(0, 20001, 500):
        group = [r for r in rows if r["step"] == step]
        a = stats([r["alpha"] for r in group])
        summary.append(dict(step=step, equivalent_epochs=step*TARGETS_PER_UPDATE/TRAIN_TARGETS,
                            alpha_mean=a["mean"], alpha_sample_sd=a["sample_sd"],
                            alpha_ci95_half=a["ci95_half"], n_seeds=a["n"]))
    save_csv(ROOT/"sgdm_alpha_seed_trajectory.csv", rows)
    save_csv(ROOT/"sgdm_alpha_trajectory_summary.csv", summary)
    style()
    epoch_figure(rows, summary)
    audit = dict(repository=REPO, archive_commit=COMMIT, workflow_run=45386899611,
                 seeds=SEEDS, raw_sources=provenance, n_model_measurements=len(rows),
                 n_unique_matrices_per_measurement=18, n_matrix_fits=3690,
                 alpha_estimator="sum(alpha_l * sqrt(num_pl_spikes_l)/(D_l+0.02)) / sum(weights)",
                 tied_embedding_count=1, matrix_size_weight=False, alpha_weighted_used=False,
                 seed_weight="equal", error_bars="95% Student-t CI, df=4, across seed model averages",
                 band_scope="pointwise, not simultaneous",
                 epoch_definition=dict(training_characters=TRAIN_TARGETS+1,
                                       training_next_character_targets=TRAIN_TARGETS,
                                       batch_size=BATCH, context=CONTEXT,
                                       targets_per_update=TARGETS_PER_UPDATE,
                                       sampling="random windows with replacement",
                                       formula="step*768/1003853"),
                 training_accuracy_history_available=False,
                 optimization_updates_performed=0)
    if args.training_evaluations:
        supplied = json.loads(args.training_evaluations.read_text())
        tr = []
        for seed in SEEDS:
            d = records[seed]
            old = next(r for r in supplied if r["seed"] == seed and r["step"] == 2000)
            for step, accuracy, provenance_text in [
                (2000, old["train_accuracy_percent"], old["provenance"]),
                (20000, 100*d["endpoint"]["metrics"]["train"]["next_character_accuracy"],
                 "original GitHub endpoint.metrics.train; archive commit " + COMMIT),
            ]:
                h = next(h for h in d["history"] if h["step"] == step)
                tr.append(dict(seed=seed, step=step, equivalent_epochs=step*TARGETS_PER_UPDATE/TRAIN_TARGETS,
                               alpha=weighted_alpha(h), train_accuracy_percent=accuracy,
                               provenance=provenance_text))
        save_csv(ROOT/"sgdm_training_accuracy_alpha_seed_values.csv", tr)
        audit["training_accuracy_summary"] = training_figure(tr)
    (ROOT/"plot_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(dict(n_seeds=5, n_measurements=len(rows),
                          figures=[p.name for p in ROOT.glob("*.png")],
                          training_accuracy_summary=audit.get("training_accuracy_summary")), indent=2))


if __name__ == "__main__":
    main()
