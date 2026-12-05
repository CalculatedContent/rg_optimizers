"""Summarize the five matched AdamH TinyShakespeare runs and archived native AdamW controls."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent / "2026-11-24_adamw_replay" / "runs"
SEEDS = tuple(range(1340, 1345))
STEPS = tuple(range(0, 20001, 500))
ROLES = ("endpoint", "validation_selected")
SPLITS = ("train", "validation", "test")
T95 = {2: 12.706204736, 3: 4.302652730, 4: 3.182446305, 5: 2.776445105}
METRICS = tuple(f"{split}_{metric}" for split in SPLITS for metric in ("ce", "ppl", "accuracy"))
SPECTRAL = ("alpha_confidence_k_over_n", "alpha_k_over_n", "layers_alpha_lt_2",
            "layers_alpha_gt_6", "valid_fits")


def read_result(path, arm, seed):
    result = json.loads(path.read_text())
    if result["arm"] != arm or result["seed"] != seed or result["completed"] is not True:
        raise ValueError(f"Unexpected identity or incomplete run: {path}")
    steps = tuple(entry["step"] for entry in result["history"])
    if steps != STEPS or result["endpoint"]["step"] != steps[-1]:
        raise ValueError(f"Unexpected trajectory: {path}")
    best = min(result["history"][1:], key=lambda entry: entry["validation_loss"])["step"]
    if best != result["validation_selected"]["step"]:
        raise ValueError(f"Validation-selected step mismatch: {path}")
    return result


def split_scores(records):
    values = {}
    for split in SPLITS:
        entry = records[split]
        ce, accuracy = entry["loss_nats_per_character"], entry["next_character_accuracy"]
        if not math.isfinite(ce) or ce < 0 or not 0 <= accuracy <= 1:
            raise ValueError(f"Invalid {split} evaluation: {entry}")
        values.update({f"{split}_ce": ce, f"{split}_ppl": math.exp(ce),
                       f"{split}_accuracy": accuracy})
    return values


def spectrum_rows(seed, step, spectrum):
    matrices = spectrum["matrices"]
    if len(matrices) != 18 or len({m["matrix"] for m in matrices}) != 18:
        raise ValueError(f"Expected 18 unique matrices at seed {seed}, step {step}")
    layers = []
    for matrix in matrices:
        if len(matrix["fits"]) > 1:
            raise ValueError(f"Multiple fits for {matrix['matrix']}")
        fit = matrix["fits"][0] if matrix["fits"] else {}
        alpha, distance = fit.get("alpha"), fit.get("D")
        tail, count = fit.get("num_pl_spikes"), fit.get("num_evals")
        valid = (fit.get("status") == "success" and isinstance(alpha, (int, float))
                 and math.isfinite(alpha) and alpha > 0 and isinstance(distance, (int, float))
                 and 0 <= distance <= 1 and type(tail) is int and type(count) is int
                 and 0 < tail <= count)
        fraction = tail / count if valid else None
        layers.append(dict(seed=seed, step=step, matrix=matrix["matrix"], alpha=alpha, D=distance,
                           k=tail, N=count, k_over_n=fraction,
                           confidence_weight=fraction / (distance + 0.02) if valid else None,
                           valid=valid, status=fit.get("status"), xmin=fit.get("xmin"),
                           xmax=fit.get("xmax"), warning=fit.get("warning")))
    valid_count = sum(row["valid"] for row in layers)
    summary = dict.fromkeys(SPECTRAL)
    summary["valid_fits"] = valid_count
    if valid_count == len(layers):
        for metric, weight in (("alpha_confidence_k_over_n", "confidence_weight"),
                               ("alpha_k_over_n", "k_over_n")):
            summary[metric] = (math.fsum(r["alpha"] * r[weight] for r in layers)
                               / math.fsum(r[weight] for r in layers))
        summary["layers_alpha_lt_2"] = sum(r["alpha"] < 2 for r in layers)
        summary["layers_alpha_gt_6"] = sum(r["alpha"] > 6 for r in layers)
    return summary, layers


def stats(values):
    values = [v for v in values if v is not None]
    n = len(values)
    mean = fmean(values) if n else None
    sd = stdev(values) if n >= 2 else None
    sem = sd / math.sqrt(n) if sd is not None else None
    radius = T95[n] * sem if sem is not None else None
    return dict(n=n, mean=mean, sd=sd, sem=sem,
                ci95_low=mean - radius if radius is not None else None,
                ci95_high=mean + radius if radius is not None else None)


def summarize(rows, metrics, **keys):
    return [dict(**keys, metric=metric, **stats([r[metric] for r in rows])) for metric in metrics]


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    per_seed, per_matrix, checkpoints, paired, effects = [], [], [], [], []
    for seed in SEEDS:
        name = f"seed_{seed}"
        experiment = read_result(ROOT / "runs" / name / "result.json", "adamh", seed)
        native = read_result(CONTROL / name / "adamw" / name / "result.json", "adamw", seed)
        at_step = {}
        for state in experiment["history"]:
            step = state["step"]
            spectral, layers = spectrum_rows(seed, step, state["alpha"])
            point = dict(seed=seed, step=step, **split_scores(state), **spectral)
            per_seed.append(point)
            per_matrix.extend(layers)
            at_step[step] = point
        for role in ROLES:
            a, b = experiment[role], native[role]
            row = at_step[a["step"]]
            a_metrics, b_metrics = split_scores(a["metrics"]), split_scores(b["metrics"])
            if any(not math.isclose(row[k], v, rel_tol=1e-8, abs_tol=1e-10)
                   for k, v in a_metrics.items()):
                raise ValueError(f"History disagrees with {role} metrics of seed {seed}")
            checkpoints.append(dict(checkpoint=role, **row))
            for metric in ("test_ce", "test_ppl", "test_accuracy"):
                paired.append(dict(checkpoint=role, seed=seed, metric=metric,
                                   adamh_step=a["step"], adamw_step=b["step"],
                                   adamh=a_metrics[metric], adamw=b_metrics[metric],
                                   adamh_minus_adamw=a_metrics[metric] - b_metrics[metric]))

    trajectories = []
    for step in STEPS:
        rows = [r for r in per_seed if r["step"] == step]
        trajectories.extend(summarize(rows, METRICS + SPECTRAL, step=step))
    checkpoint_means = []
    for role in ROLES:
        checkpoint_means.extend(summarize([r for r in checkpoints if r["checkpoint"] == role],
                                          METRICS + SPECTRAL, checkpoint=role))
        for metric in ("test_ce", "test_ppl", "test_accuracy"):
            values = [r["adamh_minus_adamw"] for r in paired
                      if r["checkpoint"] == role and r["metric"] == metric]
            effects.append(dict(checkpoint=role, metric=metric, **stats(values)))
    output = ROOT / "analysis"
    output.mkdir(exist_ok=True)
    for name, rows in (("per_seed", per_seed), ("per_matrix", per_matrix),
                       ("trajectory", trajectories), ("checkpoints", checkpoints),
                       ("checkpoint_means", checkpoint_means), ("paired_seeds", paired),
                       ("paired_effects", effects)):
        save_table(output / f"{name}.csv", rows)
    status = dict(completed=True, seeds=SEEDS, final_step=STEPS[-1],
                  measurement_count=len(per_seed), matrix_row_count=len(per_matrix),
                  complete_spectra=sum(r["valid_fits"] == 18 for r in per_seed),
                  primary="Endpoint at 20000 updates; each seed has equal weight.",
                  secondary="Each arm selects its own lowest post-initialization validation CE.",
                  inference="Pointwise two-sided Student t intervals across seeds. Differences are paired by seed.",
                  alpha_confidence_k_over_n="Normalized weights (k/N)/(D+0.02); raw alpha over 18 unique matrices.",
                  alpha_k_over_n="Normalized k/N weights alone. k=num_pl_spikes and N=num_evals.",
                  units="CE in nats per character; PPL averaged after exp(seed CE); accuracy is a fraction.",
                  paired_test_effects=effects,
                  adamh_test=[r for r in checkpoint_means if r["metric"].startswith("test_")])
    (output / "status.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
