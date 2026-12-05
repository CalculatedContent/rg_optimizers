"""Validate and analyze the matched Lion+ and HTMuon Tiny Shakespeare trajectories."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARMS = {"lionplus": "Lion+", "htmuon": "HTMuon"}
SEEDS = tuple(range(1340, 1345))
STEPS = tuple(range(0, 20001, 500))
TARGETS = {"train": 1003853, "validation": 55769, "test": 55769}
ALPHA = "alpha_confidence_k_over_n"
PPL = tuple(f"{split}_ppl" for split in TARGETS)
T95 = 2.7764451051977987


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def verify_checkpoint_bundle(folder):
    hashes = read_json(folder / "checkpoint_hashes.json")
    with ZipFile(folder / "checkpoints.zip") as archive:
        names = ["checkpoint_2000.pt", "checkpoint_20000.pt"]
        if sorted(archive.namelist()) != sorted(names) or set(hashes) != set(names):
            raise ValueError(f"Unexpected checkpoint archive members in {folder}")
        for name in names:
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Checkpoint hash mismatch in {folder / name}")


def verify_spectra(folder, history):
    with gzip.open(folder / "spectra.jsonl.gz", "rt") as stream:
        for line, point in zip(stream, history, strict=True):
            record = json.loads(line)
            expected = {m["matrix"]: m["shape"] for m in point["alpha"]["matrices"]}
            matrices = record["matrices"]
            if record["step"] != point["step"] or matrices.keys() != expected.keys():
                raise ValueError(f"Spectra do not match fitted matrices at {folder}, {point['step']}")
            for name, entry in matrices.items():
                eig = entry["eigenvalues_descending"]
                if (entry["shape"] != expected[name] or len(eig) != min(entry["shape"])
                        or any(not math.isfinite(v) or v < 0 for v in eig)
                        or any(x < y for x, y in zip(eig, eig[1:]))
                        or not math.isclose(entry["trace"], math.fsum(eig), rel_tol=1e-10, abs_tol=1e-14)):
                    raise ValueError(f"Invalid eigenspectrum in {folder} at {point['step']} for {name}")


def describe(rows, fields):
    summary = {"n_seeds": len(rows)}
    for key in fields:
        values = [r[key] for r in rows if r[key] is not None]
        summary[key + "_n"] = len(values)
        # Preserve the matched five-seed estimand when an individual PL fit fails.
        if len(values) != len(SEEDS):
            mean = sd = interval = None
        else:
            mean, sd = fmean(values), stdev(values)
            interval = T95 * sd / math.sqrt(len(values))
        summary.update({key: mean, key + "_sd": sd, key + "_ci95_half": interval})
    return summary


def plot(trajectory, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import FuncFormatter

    # Separate axes keep training and held-out scales readable. In the spectral
    # panels we show trained checkpoints only; the CSVs also retain step zero.
    colors = {"lionplus": "#945023", "htmuon": "#245d76"}
    for horizontal, filename in (("alpha", "perplexity_vs_alpha"), ("step", "perplexity_vs_step")):
        fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharey="row", layout="constrained")
        norm = LogNorm(500, 20000)
        for col, (arm, title) in enumerate(ARMS.items()):
            rows = [r for r in trajectory if r["arm"] == arm and r["step"] > 0]
            for row_index, split in enumerate(TARGETS):
                ax = axes[row_index, col]
                metric = f"{split}_ppl"
                if horizontal == "step":
                    x = [r["step"] for r in rows]
                    y = [r[metric] for r in rows]
                    ax.plot(x, y, color=colors[arm], lw=1.7)
                    ax.fill_between(x, [r[metric]-r[metric+"_sd"] for r in rows],
                                    [r[metric]+r[metric+"_sd"] for r in rows],
                                    color=colors[arm], alpha=.17)
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v/1000:g}k"))
                else:
                    ax.axvline(2, color="#777777", lw=.8, ls="--")
                    for r in rows:
                        if r[ALPHA] is not None:
                            ax.errorbar(r[ALPHA], r[metric], xerr=r[ALPHA+"_sd"], yerr=r[metric+"_sd"],
                                        fmt="o", ms=3, lw=.7, alpha=.85,
                                        color=plt.cm.viridis(norm(r["step"])))
                if col == 0:
                    ax.set_ylabel(f"{split.capitalize()} perplexity")
                if row_index == 0:
                    ax.set_title(title, loc="left", weight="bold")
                if row_index == 2:
                    ax.set_xlabel("Training updates" if horizontal == "step" else "Confidence-weighted mean layer α")
                ax.spines[["right", "top"]].set_visible(False)
        fig.suptitle("Tiny Shakespeare · five-seed means ± one SD", weight="bold")
        if horizontal == "alpha":
            cb = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=.8)
            cb.set_ticks([500, 2000, 5000, 10000, 20000], labels=["500", "2k", "5k", "10k", "20k"])
            cb.set_label("Training updates")
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{filename}.{ext}", dpi=180)
        plt.close(fig)


def main(root=ROOT):
    analyzer = root.parent / "2026-12-04_adamh" / "analyze.py"
    spec = importlib.util.spec_from_file_location("archived_shakespeare_analysis", analyzer)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)

    metrics, layers, checkpoints, provenance = [], [], [], []
    table = {}
    initial_hashes = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = root / "runs" / arm / f"seed_{seed}"
            result = previous.read_result(folder / "result.json", arm, seed)
            design = read_json(folder / "design.json")
            execution = read_json(folder / "execution.json")
            identity = {"arm": arm, "seed": seed, "design_sha256": hashlib.sha256((folder / "design.json").read_bytes()).hexdigest()}
            if result["identity"] != identity or (execution["arm"], execution["seed"]) != (arm, seed):
                raise ValueError(f"Run identity mismatch in {folder}")
            initial = execution["initial_weights_sha256"]
            if initial_hashes.setdefault(seed, initial) != initial:
                raise ValueError(f"Mismatched initialization for seed {seed}")
            verify_checkpoint_bundle(folder)
            verify_spectra(folder, result["history"])
            provenance.append(dict(**identity, initial_weights_sha256=initial, github_run=execution["github_run"], github_sha=execution["github_sha"],
                                   checkpoint_hashes=read_json(folder / "checkpoint_hashes.json")))
            tokens_per_step = design["batch_size"] * design["architecture"]["block_size"]
            for record in result["history"]:
                step = record["step"]
                for split, count in TARGETS.items():
                    if record[split]["evaluated_targets"] != count:
                        raise ValueError(f"Incomplete {split} at {folder}, step {step}")
                if not math.isclose(record["validation_loss"], record["validation"]["loss_nats_per_character"]):
                    raise ValueError(f"Validation selection metric differs from full-split CE at {folder}, step {step}")
                spectral, fitted = previous.spectrum_rows(seed, step, record["alpha"])
                for layer, matrix in zip(fitted, record["alpha"]["matrices"], strict=True):
                    fit = matrix["fits"][0] if matrix["fits"] else {}
                    raw = {"fit_" + k: v for k, v in fit.items()}
                    layers.append(dict(arm=arm, **layer, shape=json.dumps(matrix["shape"]), **raw))
                point = dict(arm=arm, seed=seed, step=step, sampled_tokens=step*tokens_per_step,
                             epoch_equivalents=step*tokens_per_step/TARGETS["train"],
                             **previous.split_scores(record), **spectral)
                table[arm, seed, step] = point
                metrics.append(point)
            for role, step in (("fixed_2000", 2000), ("endpoint", 20000),
                               ("validation_selected", result["validation_selected"]["step"])):
                point = table[arm, seed, step]
                if role in result:
                    full = previous.split_scores(result[role]["metrics"])
                    if any(not math.isclose(point[k], v, rel_tol=1e-8, abs_tol=1e-10) for k, v in full.items()):
                        raise ValueError(f"Checkpoint metrics disagree at {folder}, {role}")
                checkpoints.append(dict(checkpoint=role, **point))

    fields = previous.METRICS + previous.SPECTRAL
    trajectory, paired_seeds, paired_effects, roles = [], [], [], []
    for step in STEPS:
        for arm in ARMS:
            rows = [table[arm, seed, step] for seed in SEEDS]
            trajectory.append(dict(arm=arm, step=step, epoch_equivalents=rows[0]["epoch_equivalents"],
                                   **describe(rows, fields)))
    for role in ("fixed_2000", "endpoint", "validation_selected"):
        for arm in ARMS:
            rows = [r for r in checkpoints if r["checkpoint"] == role and r["arm"] == arm]
            roles.append(dict(checkpoint=role, arm=arm, **describe(rows, fields)))
    by_role = {(r["checkpoint"], r["arm"], r["seed"]): r for r in checkpoints}
    for checkpoint, step in [("same_step", s) for s in STEPS] + [("validation_selected", None)]:
        paired = []
        for seed in SEEDS:
            left, right = [table[arm,seed,step] if step is not None else by_role[checkpoint,arm,seed] for arm in ARMS]
            differences = {k: right[k] - left[k] for k in PPL}
            paired.append(dict(checkpoint=checkpoint, step=step, seed=seed, lionplus_step=left["step"],
                               htmuon_step=right["step"], **differences))
        paired_seeds.extend(paired)
        paired_effects.append(dict(checkpoint=checkpoint, step=step, **describe(paired, PPL)))

    out = root / "analysis"
    out.mkdir(exist_ok=True)
    for name, rows in (("per_seed", metrics), ("per_matrix", layers), ("trajectory", trajectory),
                       ("checkpoints", checkpoints), ("checkpoint_summary", roles),
                       ("paired_ppl_per_seed", paired_seeds), ("paired_ppl_summary", paired_effects)):
        write_csv(out / f"{name}.csv", rows)
    status = dict(completed=True, arms=ARMS, seeds=SEEDS, eval_steps=STEPS, split_targets=TARGETS,
                  fitted_matrix_rows=len(layers), checkpoints_evaluated=len(metrics),
                  incomplete_spectral_fits=sum(r["valid_fits"] != 18 for r in metrics),
                  alpha="Arithmetic mean over 18 unique matrices with normalized (k/num_evals)/(D+0.02) weights.",
                  uncertainty="Sample SD and pointwise two-sided 95% t interval across five seeds.",
                  epoch_equivalents="Sampled next-character targets divided by training split target count; windows sampled with replacement.",
                  paired_ppl="HTMuon minus Lion+, calculated within each matched seed before aggregation.",
                  provenance=provenance)
    (out / "summary.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    plot(trajectory, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root)
