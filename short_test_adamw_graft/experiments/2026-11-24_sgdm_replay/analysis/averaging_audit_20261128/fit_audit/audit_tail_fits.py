#!/usr/bin/env python3
"""Read archived SGDM fits only; no fitting, training, or changes to input data.

Outputs are derived from ordinary alpha, not WeightWatcher's alpha_weighted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    files: dict[str, str] = {}
    for seed in range(1340, 1345):
        source = args.source_root / f"data/raw/sgdm/runs/seed_{seed}/sgdm/seed_{seed}/result.json"
        files[str(source.relative_to(args.source_root))] = sha256(source)
        result = json.loads(source.read_text())
        assert result["completed"] and result["seed"] == seed
        history = result["history"]
        assert [record["step"] for record in history] == list(range(0, 20001, 500))
        for record in history:
            matrices = record["alpha"]["matrices"]
            assert len(matrices) == 18
            fit_rows = []
            for matrix in matrices:
                assert len(matrix["fits"]) == 1
                fit = matrix["fits"][0]
                assert fit["status"] == "success"
                alpha, d, tail = (float(fit[key]) for key in ("alpha", "D", "num_pl_spikes"))
                assert math.isfinite(alpha) and tail > 0 and d >= 0
                xmin, xmax = float(fit["xmin"]), float(fit["xmax"])
                weight = math.sqrt(tail) / (d + 0.02)
                fit_rows.append(dict(
                    seed=seed,
                    step=record["step"],
                    matrix=matrix["matrix"],
                    aliases=";".join(matrix["aliases"]),
                    shape="x".join(map(str, matrix["shape"])),
                    alpha=alpha,
                    D=d,
                    num_pl_spikes=int(tail),
                    num_evals=int(fit["num_evals"]),
                    tail_fraction=tail / fit["num_evals"],
                    xmin=xmin,
                    xmax=xmax,
                    span_decades=math.log10(xmax / xmin),
                    sigma=float(fit["sigma"]),
                    sigma_formula=(alpha - 1) / math.sqrt(tail),
                    weight=weight,
                    normalized_weight=0.0,
                    alpha_contribution=0.0,
                    alpha_minus_2_contribution=0.0,
                    validation_loss=record["validation"]["loss_nats_per_character"],
                    validation_perplexity=record["validation"]["perplexity"],
                    validation_accuracy=record["validation"]["next_character_accuracy"],
                    warning=fit.get("warning", ""),
                    status=fit["status"],
                ))
            total = sum(row["weight"] for row in fit_rows)
            for row in fit_rows:
                row["normalized_weight"] = row["weight"] / total
                row["alpha_contribution"] = row["normalized_weight"] * row["alpha"]
                row["alpha_minus_2_contribution"] = row["normalized_weight"] * (row["alpha"] - 2)
            assert abs(sum(row["normalized_weight"] for row in fit_rows) - 1) < 1e-12
            rows.extend(fit_rows)
    assert len(rows) == 5 * 41 * 18
    write_csv(out / "all_sgdm_fit_diagnostics.csv", rows)

    selected_names = (
        "transformer.h.0.attn.c_proj.weight",
        "transformer.h.0.mlp.c_proj.weight",
        "transformer.h.0.mlp.c_fc.weight",
    )
    selected_rows = [row for row in rows if row["matrix"] in selected_names]
    write_csv(out / "first_block_high_alpha_traces.csv", selected_rows)

    endpoint_rows = sorted(
        [row for row in rows if row["step"] == 20000],
        key=lambda row: (row["seed"], -row["alpha"]),
    )
    top_endpoint = []
    for seed in range(1340, 1345):
        top_endpoint.extend([row for row in endpoint_rows if row["seed"] == seed][:3])
    write_csv(out / "top_three_endpoint_alpha_by_seed.csv", top_endpoint)

    traces = defaultdict(list)
    for row in rows:
        traces[(row["seed"], row["matrix"])].append(row)
    jumps = []
    for (seed, matrix), trace in traces.items():
        trace.sort(key=lambda row: row["step"])
        for earlier, later in zip(trace[:-1], trace[1:]):
            jumps.append(dict(
                seed=seed, matrix=matrix, step_from=earlier["step"], step_to=later["step"],
                alpha_from=earlier["alpha"], alpha_to=later["alpha"],
                delta_alpha=later["alpha"]-earlier["alpha"],
                tail_from=earlier["num_pl_spikes"], tail_to=later["num_pl_spikes"],
                xmin_from=earlier["xmin"], xmin_to=later["xmin"],
                xmin_ratio=later["xmin"]/earlier["xmin"],
                xmax_from=earlier["xmax"], xmax_to=later["xmax"],
                xmax_ratio=later["xmax"]/earlier["xmax"],
                D_from=earlier["D"], D_to=later["D"],
                sigma_from=earlier["sigma"], sigma_to=later["sigma"],
                model_alpha_contribution_change=later["alpha_contribution"]-earlier["alpha_contribution"],
            ))
    jumps.sort(key=lambda row: abs(row["delta_alpha"]), reverse=True)
    write_csv(out / "adjacent_fit_changes_ranked.csv", jumps)

    by_step = {}
    for step in (2000, 8000, 20000):
        sample = [row for row in rows if row["step"] == step]
        by_step[str(step)] = dict(
            n_fits=len(sample),
            tail_lt_10=sum(row["num_pl_spikes"] < 10 for row in sample),
            tail_lt_20=sum(row["num_pl_spikes"] < 20 for row in sample),
            span_lt_quarter_decade=sum(row["span_decades"] < 0.25 for row in sample),
            span_lt_one_decade=sum(row["span_decades"] < 1 for row in sample),
            alpha_gt_6=sum(row["alpha"] > 6 for row in sample),
        )

    common = args.source_root / "data/protocol/modified/frozen_source/short_test/common.py"
    summary = dict(
        scope="Read-only SGDM archived fits, seeds 1340–1344, 41 measurements per seed, 18 unique matrices per measurement.",
        original_github_run="https://github.com/CalculatedContent/rg_optimizers/actions/runs/45386899611",
        immutable_results_commit="23ba932c01d63653985c28ef9df5ef3804ee4297",
        n_fit_records=len(rows),
        fitted_value="ordinary alpha",
        original_weight="sqrt(num_pl_spikes)/(D+0.02)",
        max_sigma_formula_absolute_error=max(abs(row["sigma"]-row["sigma_formula"]) for row in rows),
        counts_at_selected_steps=by_step,
        result_sha256=files,
        frozen_common_sha256=sha256(common),
        raw_eigenvalues_saved_in_result_history=False,
        source_read_only=True,
        training_performed=False,
        refitting_performed=False,
        diagnostic_thresholds_are_descriptive_not_recommended_acceptance_criteria=True,
    )
    summary_path = out / "tail_fit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
