"""Test the incremental value of WeightWatcher random distance on held-out groups.

Run python predict.py --input combined.csv --out validation
Input is one row per matrix from bench.py. No shuffle or shuffle pair is a case.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor


FAMILIES = ("pareto", "localized", "mixture")
FEATURES = {
    "shape": ["log_m", "log_q"],
    "distance": ["log_m", "log_q", "distance"],
    "excess": ["log_m", "log_q", "excess"],
}


def held_out(train_pool, test_pool, group, label, name):
    """Fit each model on exactly the same rows, removing the entire test group."""
    parts = []
    for key, test in test_pool.groupby(group):
        train = train_pool[train_pool[group] != key]
        if train.empty:
            raise ValueError(f"No training rows for {name}, {label}, {key}")
        if not set(train.id).isdisjoint(test.id):
            raise ValueError("Training and test matrices overlap")
        part = pd.DataFrame(dict(id=test.id, held_out=key, actual=test[label],
                                 experiment=name, label=label, n_train=len(train)))
        for model, features in FEATURES.items():
            reg = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=3,
                                      max_features=1.0, random_state=413, n_jobs=1)
            # CSV round trips can change otherwise tied split scores by 1 ULP.
            # Quantize training labels only, leaving the scoring labels intact.
            reg.fit(train[features], train[label].round(10))
            part[model] = reg.predict(test[features])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def metrics(rows):
    stats = dict(n=len(rows))
    for model in FEATURES:
        err = rows[model] - rows.actual
        stats[f"mae_{model}"] = err.abs().mean()
        stats[f"rmse_{model}"] = np.sqrt(np.mean(err ** 2))
        if model != "shape":
            stats[f"gain_{model}"] = stats["mae_shape"] - stats[f"mae_{model}"]
    return stats


def scores(predictions):
    folds, overall = [], []
    for (name, label), rows in predictions.groupby(["experiment", "label"], sort=False):
        key = dict(experiment=name, label=label)
        stats = []
        for group, part in rows.groupby("held_out", sort=False):
            result = dict(**key, held_out=group, n_train=part.n_train.iloc[0], **metrics(part))
            folds.append(result)
            stats.append(result)
        fold = pd.DataFrame(stats)
        summary = dict(**key, folds=len(fold), **metrics(rows))
        for model in FEATURES:
            summary[f"macro_mae_{model}"] = fold[f"mae_{model}"].mean()
            if model != "shape":
                summary[f"wins_{model}"] = (fold[f"gain_{model}"] > 0).sum()
        overall.append(summary)
    return pd.DataFrame(overall), pd.DataFrame(folds)


def fixed_shape(rows, label, sample):
    """Avoid counting repeat frames as new alpha levels in conditional ranks."""
    for (family, m, n), block in rows.groupby(["family", "m", "n"]):
        ranks = block
        if label == "target":
            ranks = block.groupby(label, as_index=False)[["distance", "excess"]].median()
        if len(ranks) < 3 or ranks[label].nunique() < 2:
            continue
        record = dict(sample=sample, label=label, family=family, m=m, n=n, q=n/m,
                      matrices=len(block), points=len(ranks))
        for feature in ("distance", "excess"):
            record[f"rho_{feature}"] = (
                spearmanr(ranks[feature], ranks[label]).statistic
                if ranks[feature].nunique() > 1 else np.nan
            )
        yield record


def rank_summary(ranks):
    for key, block in ranks.groupby(["sample", "label", "family"], sort=False):
        result = dict(zip(("sample", "label", "family"), key))
        result["shapes"] = len(block)
        for feature in ("distance", "excess"):
            rho = block[f"rho_{feature}"].dropna()
            result[f"defined_{feature}"] = len(rho)
            result[f"negative_{feature}"] = (rho < 0).sum()
            result[f"median_rho_{feature}"] = rho.median()
        yield result


def valid(frame, label):
    status = "slope_status" if label == "alpha" else "mle_status"
    return frame[status].eq("ok") & np.isfinite(frame[label])


def benchmarks(synth):
    for family, block in synth.groupby("family"):
        for label in ("alpha", "alpha_mle"):
            rows = block[valid(block, label)]
            err = rows[label] - rows.target
            yield dict(family=family, label=label, total=len(block), valid=len(rows),
                       mae=err.abs().mean(), bias=err.mean(), rmse=np.sqrt(np.mean(err**2)))


def report(summary, conditional, real):
    lines = [
        "# Does random distance improve prediction of alpha?",
        "",
    ]
    if "target" in summary.label.values:
        synthetic = summary[summary.label == "target"].set_index("experiment")
        base, localized = synthetic.loc["pareto"], synthetic.loc["pareto_to_localized"]
        lines += [
            f"Adding distance to a Pareto model changes its held-out MAE from "
            f"{base.mae_shape:.3f} to {base.mae_distance:.3f} on dense Pareto matrices. "
            f"On localized matrices with the same spectra the change is from "
            f"{localized.mae_shape:.3f} to {localized.mae_distance:.3f}. "
            "The transfer test changes singular vectors while holding the planted "
            "exponents, dimensions and eigenvalues fixed.",
            "",
        ]
    if len(real):
        slope = summary[summary.label == "alpha"].set_index("experiment")
        family, panel = slope.loc["real_family"], slope.loc["real_panel"]
        lines += [
            f"On trained layers, adding distance changes MAE against the fitted slope "
            f"from {family.mae_shape:.3f} to {family.mae_distance:.3f} with individual "
            f"families held out and from {panel.mae_shape:.3f} to {panel.mae_distance:.3f} "
            "when the three Shakespeare families share a fold.",
            "",
        ]
    lines += [
        "Each entry is a mean absolute error in alpha units, pooling held-out matrices. "
        "Lower is better. A win means strictly lower MAE than shape alone in that fold. "
        "The CSV also gives equal-fold means and pooled RMSE.",
        "",
        "| Experiment | Label | Matrices | Shape | + distance | + excess | Distance wins | Excess wins |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(f"| {row.experiment} | {row.label} | {row.n} | {row.mae_shape:.4f} | "
                     f"{row.mae_distance:.4f} | {row.mae_excess:.4f} | "
                     f"{row.wins_distance}/{row.folds} | {row.wins_excess}/{row.folds} |")
    lines += [
        "",
        "Each model uses 64 extremely randomized trees with a minimum of three samples per "
        "leaf, all features available and seed 413. Training labels are rounded to ten "
        "decimals to stabilize ties after CSV export. The baseline uses log M and log Q. "
        "One model adds mean random distance and another adds distance minus the mean "
        "shuffle-to-shuffle distance. The settings are fixed across folds. Positive gain "
        "in the CSV means lower MAE than shape alone.",
        "",
    ]
    if "target" in summary.label.values:
        lines += [
            "Synthetic tests exclude the entire test M from training, across all shapes, "
            "seeds and target exponents. The pooled model receives no family indicator. "
            "Transfer rows train on Pareto alone and test on a different construction. "
            "Gaussian and Student controls have no planted spectral exponent. "
            "Repeated frames across exponents and the shared Pareto and localized spectra "
            "make matrix counts dependent. Large M may also have fewer planted levels. "
            "Direct spectral estimator errors are in `estimator_errors.csv`.",
            "",
        ]
    if len(real):
        lines += [
            f"Real fits cover {valid(real, 'alpha').sum()} of {len(real)} matrices for the "
            f"slope estimator and {valid(real, 'alpha_mle').sum()} for MLE. "
            "These labels measure agreement with a fit. The true exponent is unknown. "
            "Each family fold holds out all its layers and checkpoints. The panel split "
            "also keeps all Shakespeare optimizers together. Matched rows require both "
            "estimates to be valid. Related layers, seeds and checkpoints limit generalization.",
            "",
        ]
    lines += [
        "## Within a fixed family and shape",
        "",
        "Entries are median Spearman correlations over shapes, with the number of negative "
        "correlations divided by the number defined. A shape needs at least three points, "
        "two distinct labels and a varying predictor. Synthetic points are medians across "
        "frames at each planted exponent. Real points are individual matrices. These "
        "summaries are descriptive and have no independence-based significance tests.",
        "",
        "| Sample | Family | Label | Distance | Negative | Excess | Negative |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in conditional.itertuples():
        lines.append(f"| {row.sample} | {row.family} | {row.label} | "
                     f"{row.median_rho_distance:.3f} | {row.negative_distance}/{row.defined_distance} | "
                     f"{row.median_rho_excess:.3f} | {row.negative_excess}/{row.defined_excess} |")
    return "\n".join(lines) + "\n"


def run(path, out):
    data = pd.read_csv(path).sort_values("id")
    if data.id.isna().any() or data.id.duplicated().any():
        raise ValueError("Expected one unique id per matrix")
    data["log_m"] = np.log(data.m)
    data["log_q"] = np.log(data.q)
    if not np.isfinite(data[["log_m", "log_q", "distance", "excess"]]).all().all():
        raise ValueError("Non-finite predictor")
    out.mkdir(exist_ok=True, parents=True)
    synth = data[(data.source == "synthetic") & data.family.isin(FAMILIES)
                 & np.isfinite(data.target)]
    real = data[data.source == "real"].copy()
    real["panel"] = real.family.str.replace(r"^shakespeare_.*$", "shakespeare", regex=True)
    predictions, ranks = [], []
    if len(synth):
        # Evaluate the same Pareto model on all three families at each held-out M.
        transfer = held_out(synth[synth.family == "pareto"], synth, "m", "target", "pareto")
        transfer["experiment"] = transfer.id.map(synth.set_index("id").family).map(
            {f: f"pareto_to_{f}" if f != "pareto" else f for f in FAMILIES}
        )
        predictions.append(transfer[transfer.experiment == "pareto"])
        for family in ("localized", "mixture"):
            subset = synth[synth.family == family]
            predictions.append(held_out(subset, subset, "m", "target", family))
        predictions.append(held_out(synth, synth, "m", "target", "pooled"))
        predictions.append(transfer[transfer.experiment != "pareto"])
        ranks.extend(fixed_shape(synth, "target", "synthetic"))
        pd.DataFrame(benchmarks(synth)).to_csv(out / "estimator_errors.csv", index=False)
    if len(real):
        both = valid(real, "alpha") & valid(real, "alpha_mle")
        for label in ("alpha", "alpha_mle"):
            rows = real[valid(real, label)]
            for group in ("family", "panel"):
                predictions.append(held_out(rows, rows, group, label, f"real_{group}"))
            ranks.extend(fixed_shape(rows, label, "real"))
            if not valid(real, "alpha").equals(valid(real, "alpha_mle")):
                matched = real[both]
                predictions.append(held_out(matched, matched, "family", label, "real_matched"))
    summary, folds = scores(pd.concat(predictions, ignore_index=True))
    detail = pd.DataFrame(ranks)
    conditional = pd.DataFrame(rank_summary(detail))
    for name, table in [("summary", summary), ("folds", folds), ("fixed_shape", detail),
                        ("rank_summary", conditional)]:
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "findings.md").write_text(report(summary, conditional, real), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.input, args.out)
