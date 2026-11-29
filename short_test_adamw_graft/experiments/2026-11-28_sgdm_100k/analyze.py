#!/usr/bin/env python3
"""Aggregate the five SGDM continuations without filling missing observations.

The primary figure uses true test accuracy at the common 20k--100k horizons.
The secondary figure retains the complete validation history, including step 0.
Both use the original frozen confidence/tail weighting and equal seed weights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.stats import t


HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(1340, 1345))
START = 20_000
TARGET = 100_000
INTERVAL = 500
TARGETS_HELD_OUT = 55_769
FROZEN_REPORT = (HERE.parent / "2026-11-24_five_seeds" / "frozen_source"
                 / "short_test_adamw_graft" / "report.py")
PARENT_MANIFEST = HERE / "parent_manifest.json"
PARENT_COMMIT = "23ba932c01d63653985c28ef9df5ef3804ee4297"
ALPHA_KEY = "confidence_tail_weighted_alpha"
SPLITS = ("validation", "test", "training_sampled")
METRIC_SUFFIXES = ("ce_nats_per_character", "accuracy_percent", "perplexity")
METRICS = ("alpha",) + tuple(f"{s}_{m}" for s in SPLITS for m in METRIC_SUFFIXES)
INK, MUTED, GRID = "#203149", "#59677A", "#E1E7EE"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_provenance(data: dict, path: Path, seed: int,
                      manifest_path: Path = PARENT_MANIFEST) -> dict:
    """Bind each continuation to its design and unchanged archived 20k history."""
    context = f"seed {seed} ({path})"
    require(manifest_path.is_file(), f"{context}: parent manifest is missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    require(manifest.get("repository") == "CalculatedContent/rg_optimizers"
            and manifest.get("parent_checkpoint_commit") == PARENT_COMMIT
            and manifest.get("parent_experiment") == "short_test_adamw_graft/experiments/2026-11-24_sgdm_replay",
            f"{context}: parent manifest refers to an unexpected experiment")
    require(isinstance(manifest.get("seeds"), dict)
            and set(manifest["seeds"]) == {str(s) for s in SEEDS},
            f"{context}: parent manifest must contain the five expected seeds")
    parent = manifest["seeds"][str(seed)]
    parent_identity = parent.get("identity", {})
    require(parent_identity.get("seed") == seed and parent_identity.get("arm") == "sgdm",
            f"{context}: parent manifest identity mismatch")
    identity = data["identity"]
    require(data.get("parent_archive_sha256") == parent.get("archive_sha256")
            and isinstance(parent.get("archive_sha256"), str) and len(parent["archive_sha256"]) == 64,
            f"{context}: parent archive checksum does not match manifest")
    require(identity.get("parent_identity") == parent_identity,
            f"{context}: continuation parent identity does not match manifest")
    design_path = path.parent / "design.json"
    require(design_path.is_file(), f"{context}: design.json is missing")
    design = json.loads(design_path.read_bytes())
    design_hash = canonical_hash(design)
    require(identity.get("design_sha256") == design_hash,
            f"{context}: canonical design hash does not match continuation identity")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    require(design.get("seed") == seed and design.get("parent_identity") == parent_identity
            and design.get("parent_archive_sha256") == parent["archive_sha256"]
            and design.get("parent_checkpoint_commit") == PARENT_COMMIT
            and design.get("parent_step") == START
            and design.get("parent_manifest_sha256") == manifest_hash,
            f"{context}: design parent provenance disagrees with manifest")
    require(design.get("schedule") == {
                "max_steps": TARGET, "warmup_steps": 100, "cosine_end": 17000,
                "floor_fraction": .1, "eval_every": INTERVAL,
                "checkpoint_every": INTERVAL, "grad_clip": 1.0},
            f"{context}: continuation schedule changed; the original 0.01 LR floor must be preserved")
    require(design.get("recipe") == {"optimizer": "SGDM", "peak_lr": .1,
                "momentum": .9, "weight_decay": 0., "dampening": 0., "nesterov": False},
            f"{context}: continuation optimizer recipe changed")
    history = data["history"]
    # Copy only the dictionaries whose top-level fields we remove; nested alpha
    # and validation objects are never modified. Every original field remains
    # covered by the archived canonical hash, including timing and fit details.
    original_prefix = [dict(row) for row in history if row["step"] <= START]
    require([row["step"] for row in original_prefix] == list(range(0, START + 1, INTERVAL)),
            f"{context}: original history prefix is incomplete")
    original_prefix[-1] = {k: v for k, v in original_prefix[-1].items()
                           if k not in {"test", "training_sampled", "confidence_tail_weighted_alpha"}}
    original_hash = canonical_hash(original_prefix)
    require(original_hash == parent.get("history_sha256"),
            f"{context}: original 0..20k history differs from the archived parent")
    return {"provenance_verified": True, "parent_manifest_sha256": manifest_hash,
            "parent_archive_sha256": parent["archive_sha256"],
            "original_history_sha256": original_hash, "design_sha256": design_hash}


def load_report(path: Path):
    require(path.is_file(), f"Frozen alpha report does not exist: {path}")
    spec = importlib.util.spec_from_file_location("sgdm_100k_frozen_report", path)
    require(spec is not None and spec.loader is not None, "Cannot load frozen alpha report")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.MATRIX_COUNT == 18, "Frozen alpha report must require 18 matrices")
    return module


def split_metrics(value: Any, split: str, context: str) -> dict:
    """Convert a recorded evaluation; absent metrics remain None in the CSV."""
    out = {f"{split}_{suffix}": None for suffix in METRIC_SUFFIXES}
    out[f"{split}_evaluated_targets"] = None
    if value is None:
        return out
    require(isinstance(value, dict), f"{context}: {split} must be an evaluation object")
    keys = ("loss_nats_per_character", "perplexity", "next_character_accuracy", "evaluated_targets")
    require(all(k in value for k in keys), f"{context}: incomplete {split} evaluation")
    ce, ppl, acc, count = (value[k] for k in keys)
    require(finite_number(ce) and ce >= 0, f"{context}: invalid {split} cross-entropy")
    require(finite_number(ppl) and ppl >= 1, f"{context}: invalid {split} perplexity")
    require(finite_number(acc) and 0 <= acc <= 1, f"{context}: accuracy must be a fraction in [0,1]")
    require(type(count) is int and count > 0, f"{context}: invalid evaluated target count")
    if split in ("test", "validation"):
        require(count == TARGETS_HELD_OUT, f"{context}: {split} has {count} targets, expected {TARGETS_HELD_OUT}")
    require(math.isclose(math.log(ppl), ce, rel_tol=1e-8, abs_tol=1e-8),
            f"{context}: {split} perplexity and CE disagree")
    out.update({f"{split}_ce_nats_per_character": ce,
                f"{split}_accuracy_percent": 100 * acc,
                f"{split}_perplexity": ppl,
                f"{split}_evaluated_targets": count})
    return out


def observation(seed: int, record: dict, report) -> tuple[dict, list[dict]]:
    step = record.get("step")
    context = f"seed {seed}, step {step}"
    require(type(step) is int and 0 <= step <= TARGET and step % INTERVAL == 0,
            f"{context}: invalid saved observation step")
    alpha_summary, matrices = report.extract_spectrum(record.get("alpha"))
    alpha = alpha_summary.get(ALPHA_KEY)
    require(alpha_summary["unique_matrices"] == 18 and alpha_summary["valid_matrix_fits"] == 18
            and len(matrices) == 18 and finite_number(alpha),
            f"{context}: alpha requires exactly 18 unique successful matrix fits")
    sw = math.fsum(m["confidence_weight"] for m in matrices)
    variance = math.fsum(m["confidence_weight"] * (m["fit_alpha"] - alpha) ** 2
                         for m in matrices) / sw
    row = {"seed": seed, "step": step, "alpha": alpha, "n_matrices": 18,
           "weighted_layer_alpha_variance": variance,
           "weighted_layer_alpha_sd": math.sqrt(variance)}
    require(record.get("validation") is not None, f"{context}: missing validation evaluation")
    if step >= START:
        require(record.get("test") is not None, f"{context}: missing true test evaluation at/after 20k")
        require(record.get("training_sampled") is not None,
                f"{context}: missing sampled training evaluation at/after 20k")
    for split in SPLITS:
        row.update(split_metrics(record.get(split), split, context))
    if "validation_loss" in record:
        require(math.isclose(record["validation_loss"], row["validation_ce_nats_per_character"],
                             rel_tol=1e-10, abs_tol=1e-10), f"{context}: validation_loss disagrees with evaluation")
    # The original evaluator recorded fixed-sample training CE, but no accuracy.
    # Do not turn the optimization minibatch loss or an ambiguous training_loss
    # field into a sampled evaluation, and never infer accuracy from CE.
    old_ce = record.get("train_sample_loss")
    if old_ce is not None:
        require(finite_number(old_ce) and old_ce >= 0, f"{context}: invalid legacy sampled training CE")
        if record.get("training_sampled") is None:
            row["training_sampled_ce_nats_per_character"] = old_ce
            row["training_sampled_ce_source"] = "original_fixed_sample_train_sample_loss"
        else:
            require(math.isclose(old_ce, row["training_sampled_ce_nats_per_character"],
                                 rel_tol=1e-6, abs_tol=1e-6),
                    f"{context}: legacy and new sampled training CE disagree")
    row.setdefault("training_sampled_ce_source",
                   "recorded_training_sampled_evaluation" if record.get("training_sampled") is not None else None)
    row["legacy_training_loss_unclassified"] = record.get("training_loss")
    row["learning_rate"] = record.get("lr")
    row["last_minibatch_loss"] = record.get("last_minibatch_loss")
    row["gradient_norm_before_clip"] = record.get("gradient_norm_before_clip")
    layer_rows = [{"seed": seed, "step": step, **m} for m in matrices]
    return row, layer_rows


def load_run(path: Path, seed: int, report, allow_incomplete: bool,
             manifest_path: Path = PARENT_MANIFEST) -> tuple[list, list, dict]:
    source_bytes = path.read_bytes()
    data = json.loads(source_bytes)
    context = f"seed {seed} ({path})"
    require(isinstance(data, dict), f"{context}: result must be an object")
    identity = data.get("identity", {})
    require(identity.get("seed") == seed, f"{context}: identity seed mismatch")
    if "arm" in identity:
        require(identity["arm"] == "sgdm", f"{context}: expected SGDM arm")
    require(data.get("target") == TARGET, f"{context}: target must be {TARGET}")
    step = data.get("step")
    require(type(step) is int and START <= step <= TARGET,
            f"{context}: result step must lie between 20k and 100k")
    completed = data.get("completed")
    require(type(completed) is bool, f"{context}: completed must be a boolean")
    require(not completed or step == TARGET, f"{context}: completed result is short of target")
    if not allow_incomplete:
        require(completed and step == TARGET, f"{context}: continuation is incomplete; use --allow-incomplete to inspect saved progress")
    history = data.get("history")
    require(isinstance(history, list), f"{context}: missing history")
    # A signal may save the resumable training state between evaluation steps.
    # Only the recorded 500-update observations belong in the trajectory.
    last_observation = step // INTERVAL * INTERVAL
    expected = list(range(0, last_observation + 1, INTERVAL))
    require([r.get("step") for r in history] == expected,
            f"{context}: history must contain every step 0..{last_observation} at intervals of {INTERVAL}, exactly once in order")
    provenance = verify_provenance(data, path, seed, manifest_path)
    rows, layers = [], []
    for r in history:
        flat, matrix_rows = observation(seed, r, report)
        rows.append(flat)
        layers.extend(matrix_rows)
    status = {"seed": seed, "step": step, "last_observation_step": last_observation,
              "target": TARGET, "completed": completed,
              "history_observations": len(rows), "expected_complete_observations": 201,
              "test_observations_at_or_after_20k": sum(r["step"] >= START for r in rows),
              "source": str(path), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
              **provenance}
    return rows, layers, status


def summarize(rows: list[dict]) -> list[dict]:
    """Only common five-seed horizons receive aggregate means or intervals."""
    grouped: dict[int, list] = {}
    for row in rows:
        grouped.setdefault(row["step"], []).append(row)
    out = []
    for step, group in sorted(grouped.items()):
        seeds = sorted(r["seed"] for r in group)
        require(len(seeds) == len(set(seeds)), f"Duplicate seed observation at step {step}")
        if seeds != list(SEEDS):
            continue
        result = {"step": step, "n_seeds": 5}
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            result[metric + "_n_seeds"] = len(values)
            mean = sd = half = None
            if len(values) == 5:
                mean, sd = fmean(values), stdev(values)
                half = float(t.ppf(.975, 4)) * sd / math.sqrt(5)
            result.update({metric + "_mean": mean, metric + "_sample_sd": sd,
                           metric + "_ci95_halfwidth": half})
        out.append(result)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def plot_trajectory(summary: list[dict], split: str, output: Path) -> str | None:
    metric = f"{split}_accuracy_percent"
    points = [r for r in summary if r[metric + "_n_seeds"] == 5
              and (split != "test" or r["step"] >= START)]
    if not points:
        return None
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#BAC5D2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(12.4, 8.3))
    fig.subplots_adjust(left=.09, right=.97, top=.81, bottom=.29)
    split_title = "True test" if split == "test" else "Validation"
    first, last = points[0]["step"], points[-1]["step"]
    fig.text(.09, .96, f"Shakespeare GPT: {split_title.lower()} accuracy versus average α",
             fontsize=20, weight="bold", va="top")
    fig.text(.09, .91, f"SGD + momentum  ·  Five-seed means  ·  {first:,}–{last:,} updates  ·  Every {INTERVAL:,} updates",
             fontsize=11.3, color=MUTED, va="top")
    x = [r["alpha_mean"] for r in points]
    y = [r[metric + "_mean"] for r in points]
    xe = [r["alpha_ci95_halfwidth"] for r in points]
    ye = [r[metric + "_ci95_halfwidth"] for r in points]
    steps = [r["step"] for r in points]
    norm = Normalize(first, last if last > first else first + INTERVAL)
    ax.axvline(2, color="#75839A", ls="--", lw=1.1, zorder=0)
    ax.grid(color=GRID, lw=.7, alpha=.9)
    ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor="#A9B2BF",
                alpha=.25, elinewidth=.7, zorder=1)
    ax.plot(x, y, color="#8190A3", lw=.9, alpha=.65, zorder=2)
    dots = ax.scatter(x, y, c=steps, cmap="viridis", norm=norm, s=32,
                      edgecolors="white", linewidths=.35, zorder=3)
    low_x, high_x = min([2.] + [a-b for a, b in zip(x, xe)]), max([2.] + [a+b for a, b in zip(x, xe)])
    low_y, high_y = min(a-b for a, b in zip(y, ye)), max(a+b for a, b in zip(y, ye))
    padx, pady = max((high_x-low_x)*.12, .08), max((high_y-low_y)*.20, .8)
    ax.set_xlim(low_x-padx, high_x+padx)
    ax.set_ylim(max(0., low_y-pady), min(100., high_y+pady))
    for index, offset, align in [(0, (14, -27), "left"), (-1, (-14, 18), "right")]:
        if index == -1 and len(points) == 1:
            continue
        r = points[index]
        ax.annotate(f"{r['step']:,} updates", (r["alpha_mean"], r[metric + "_mean"]),
                    xytext=offset, textcoords="offset points", ha=align, fontsize=10,
                    weight="bold", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .7},
                    zorder=4)
    ax.set_xlabel("Confidence-weighted, tail-adjusted average α", fontsize=12)
    ax.set_ylabel(f"{split_title} next-character accuracy (%)", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(7))
    cax = fig.add_axes([.27, .18, .52, .025])
    cb = fig.colorbar(dots, cax=cax, orientation="horizontal")
    cb.locator = MaxNLocator(5, integer=True)
    cb.formatter = FuncFormatter(lambda v, _: f"{int(v):,}")
    cb.update_ticks()
    cb.set_label("Completed training updates", fontsize=10, labelpad=6)
    fig.text(.09, .088, f"All {len(points)} recorded common horizons are plotted in chronological order; no smoothing or interpolation.",
             fontsize=9.5, color=MUTED)
    fig.text(.09, .057, "Bars: 95% Student-t confidence intervals across five seeds. Dashed line: α = 2.",
             fontsize=9.5, color=MUTED)
    fig.text(.09, .026, "Within each model: 18 matrices, weights √(tail eigenvalue count) / (KS distance + 0.02).",
             fontsize=9.5, color=MUTED)
    name = f"SGDM_Shakespeare_{split.title()}_Accuracy_vs_Alpha_Through_{last}"
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.18)
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
    return name


def analyze(runs: Path, output: Path, report_path: Path, allow_incomplete: bool,
            no_plots: bool = False, manifest_path: Path = PARENT_MANIFEST) -> dict:
    report = load_report(report_path)
    rows, matrices, seed_status, missing = [], [], [], []
    for seed in SEEDS:
        path = runs / f"seed_{seed}" / "result.json"
        if not path.is_file():
            missing.append(seed)
            require(allow_incomplete, f"Missing seed result: {path}")
            continue
        r, m, state = load_run(path, seed, report, allow_incomplete, manifest_path)
        rows.extend(r)
        matrices.extend(m)
        seed_status.append(state)
    require(rows, "No saved seed observations are available")
    summary = summarize(rows)
    test = [r for r in summary if r["step"] >= START and r["test_accuracy_percent_n_seeds"] == 5]
    if test:
        require([r["step"] for r in test] == list(range(START, test[-1]["step"] + 1, INTERVAL)),
                "Common true test trajectory has a missing horizon")
    complete = not missing and all(s["completed"] and s["step"] == TARGET for s in seed_status)
    if complete:
        require(len(rows) == 1005 and len(summary) == 201 and len(test) == 161,
                "Complete run must contain 1,005 seed observations, 201 validation horizons, and 161 test horizons")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "per_matrix.csv", matrices)
    write_csv(output / "trajectory.csv", summary)
    figures = []
    if not no_plots:
        for split in ("test", "validation"):
            name = plot_trajectory(summary, split, output)
            if name:
                figures.append(name)
    status = {"complete": complete, "validation_passed": True, "target_step": TARGET,
              "expected_seeds": list(SEEDS), "available_seeds": [s["seed"] for s in seed_status],
              "missing_seeds": missing, "seed_status": seed_status,
              "seed_observations": len(rows), "matrix_observations": len(matrices),
              "common_validation_horizons": len(summary),
              "common_validation_start": summary[0]["step"] if summary else None,
              "common_validation_end": summary[-1]["step"] if summary else None,
              "common_test_horizons": len(test), "common_test_start": test[0]["step"] if test else None,
              "common_test_end": test[-1]["step"] if test else None,
              "all_plotted_horizons_have_five_seeds": True, "interval": INTERVAL,
              "alpha_formula": "sum(alpha_l * sqrt(n_tail_l)/(D_l+0.02)) / sum(sqrt(n_tail_l)/(D_l+0.02)); 18 unique matrices",
              "uncertainty": "Two-sided 95% Student-t intervals of equal-weight seed means, df=4; no independence assumed across steps",
              "missing_metrics": "Missing original test/training-accuracy measurements remain empty; no interpolation or inferred accuracy",
              "primary_figure": figures[0] if figures and test else None, "figures": figures,
              "frozen_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest()}
    (output / "status.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    (output / "trajectory.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=HERE / "runs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "analysis")
    parser.add_argument("--frozen-report", type=Path, default=FROZEN_REPORT)
    parser.add_argument("--parent-manifest", type=Path, default=PARENT_MANIFEST)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Inspect available results; plot only horizons shared by all five seeds")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    status = analyze(args.runs_dir, args.output_dir, args.frozen_report,
                     args.allow_incomplete, args.no_plots, args.parent_manifest)
    print(json.dumps({k: status[k] for k in ("complete", "missing_seeds", "seed_observations",
                     "common_validation_horizons", "common_test_horizons", "common_test_start",
                     "common_test_end", "primary_figure")}, indent=2))


if __name__ == "__main__":
    main()
