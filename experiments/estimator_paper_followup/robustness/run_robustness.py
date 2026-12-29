"""Hold one source of misspecification at a time against paired baselines."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import betaincinv

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "estimator_paper_silverstein"))
from compare import METHODS, compare, spectrum
from run import mp_draw, rng_for, write

CASES = ("baseline", "distorted_bulk", "smooth_crossover", "truncated_tail")
MODELS = ("direct_esd", "covariance")
PI = 0.25
CAP = 10.
H = 8.


def tail_quantile(u, alpha, onset, case):
    """Inverse CDF. The smooth case matches grid.tail_values(..., 'soft', ...)."""
    if case == "smooth_crossover":
        beta = (alpha - 1) / H
        # Work from the survival probability to preserve large observations.
        v = betaincinv(beta, 1 - beta, 1 - u)
        return onset * ((1 - v) / v) ** (1 / H)
    if case == "truncated_tail":
        u = u * (1 - CAP ** (1 - alpha))
    return onset * np.exp(-np.log1p(-u) / (alpha - 1))


def draw(model, m, n, alpha, rep, split, case):
    # Deliberately exclude case to match all random inputs within each split.
    seed = ("robustness-v1", model, m, n, float(alpha), rep, split)
    rng = rng_for(*seed)
    if model == "direct_esd":
        mask = np.arange(m) >= m - round(PI * m)
        bulk = mp_draw(rng, int((~mask).sum()), m / n)
        onset = .25 * (1 + np.sqrt(m / n)) ** 2
    else:
        mask = rng.random(m) < PI
        bulk = np.ones(int((~mask).sum()))
        onset = 2.
    scale = rng.choice([.5, 1.5], size=bulk.size)
    tau = np.empty(m)
    tau[~mask] = bulk * scale if case == "distorted_bulk" else bulk
    u = np.maximum(rng.random(mask.sum()), np.finfo(float).eps)
    tau[mask] = tail_quantile(u, alpha, onset, case)
    if model == "direct_esd":
        ids = np.argsort(tau)[::-1]
        return dict(x=tau[ids], labels=mask[ids]), onset
    w = rng.standard_normal((m, n)) * np.sqrt(tau[:, None] / n)
    x, vectors = spectrum(w, need_vectors=(split == "train"))
    data = dict(x=x, population=tau, mask=mask)
    if vectors is not None:
        data["projector"] = (vectors[mask, :] ** 2).sum(axis=0)
    return data, onset


def summarize(rows, out):
    df = pd.DataFrame(rows)
    group = ["model", "m", "Q", "generator_alpha", "case", "method"]
    if df.duplicated(group + ["rep"]).any():
        raise ValueError("Duplicate fit")
    ok = df.status.eq("ok")
    scores = ["heldout_full_ks", "heldout_logsurvival_rmse", "generator_abs_deviation",
              "tail_precision", "tail_recall", "projector_precision", "projector_recall", "k"]
    scored = df.reindex(columns=group + ["rep", "status"] + scores).copy()
    scored[scores] = scored[scores].where(ok, np.nan, axis=0)
    scored["valid"] = ok.astype(int)
    scored["errors"] = df.status.eq("error").astype(int)
    g = scored.groupby(group)
    summary = pd.concat([g.size().rename("attempted"), g[["valid", "errors"]].sum(),
                         g[scores].mean().add_suffix("_mean"),
                         g[scores].count().add_suffix("_n")], axis=1)
    summary.to_csv(out / "summary.csv")
    paired = []
    for key, sub in scored.groupby(group[:4]):
        for case, method in product(CASES, METHODS):
            current = sub[(sub.case == case) & (sub.method == method)].set_index("rep")
            for control, reference in [("baseline", method), (case, "MLE_KS10")]:
                if (case, method) == (control, reference):
                    continue
                other = sub[(sub.case == control) & (sub.method == reference)].set_index("rep")
                for metric in scores:
                    delta = (current[metric] - other[metric]).dropna()
                    if delta.empty:
                        continue
                    paired.append(dict(zip(group, (*key, case, method)),
                                       reference_case=control, reference_method=reference,
                                       metric=metric, n=len(delta), mean_delta=delta.mean(),
                                       se_delta=delta.sem(), fraction_lower=(delta < 0).mean()))
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    table = ["# Synthetic robustness", "",
             f"Fits with status ok: {ok.sum()} / {len(df)}. Means use valid fits only.",
             "Held-out full CDF KS, averaged over generating exponents and replicates.",
             "Inspect summary.csv for denominators and paired.csv for matched changes.", "",
             "| Model | Case | Method | Valid / attempted | Held-out KS |",
             "|---|---|---|---:|---:|"]
    for (model, case, method), s in scored.groupby(["model", "case", "method"]):
        ks = s.heldout_full_ks.mean()
        table.append(f"| {model} | {case} | {method} | {s.valid.sum()} / {len(s)} | {ks:.4f} |")
    (out / "summary.md").write_text("\n".join(table) + "\n")
    missing = summary[summary.valid == 0]
    if not missing.empty:
        print("No valid fits for these cells:", missing.index.tolist(), flush=True)
    if (summary.errors == summary.attempted).any() or not paired:
        raise RuntimeError("No evaluable comparisons or an estimator failed every fit in a cell")


def run(m, Q, alphas, reps, out):
    n = m * Q
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fits.jsonl"
    if path.exists():
        raise FileExistsError(path)
    saved, rows = {}, []
    for model, a, rep, case in product(MODELS, alphas, range(reps), CASES):
        train, onset = draw(model, m, n, a, rep, "train", case)
        test, _ = draw(model, m, n, a, rep, "test", case)
        x = train["x"]
        direct = model == "direct_esd"
        label = f"{model}_{m}_{n}_{a}_{rep}_{case}"
        for split, data in [("train", train), ("test", test)]:
            for field, value in data.items():
                saved[f"{label}_{split}_{field}"] = value
        meta = dict(panel="robustness", matrix_id=label, model=model, m=m, n=n, Q=Q,
                    case=case, rep=rep, generator_alpha=a, generator_onset=onset, pi=PI,
                    upper_cap=CAP * onset if case == "truncated_tail" else None,
                    truth_esd_alpha=a if direct and case != "truncated_tail" else None,
                    truth_population_alpha=a if not direct and case != "truncated_tail" else None,
                    population_realized_rank=None if direct else int(train["mask"].sum()),
                    spectrum_sha256=sha256(x.tobytes()).hexdigest())
        for method in METHODS:
            row = compare(method, x, (m, n), meta, hold=test["x"],
                          labels=train.get("labels"), projection=train.get("projector"))
            if row.get("alpha") is not None:
                row["generator_abs_deviation"] = abs(row["alpha"] - a)
            write(path, row)
            rows.append(row)
        if case == CASES[-1]:
            print(model, m, Q, a, rep + 1, "/", reps, flush=True)
    np.savez_compressed(out / "inputs.npz", **saved)
    summarize(rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, required=True)
    p.add_argument("--Q", type=int, required=True)
    p.add_argument("--alphas", nargs="+", type=float, default=[1.8, 2., 2.5])
    p.add_argument("--reps", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.m < 32 or args.Q < 1 or any(not 1 < a < H + 1 for a in args.alphas):
        p.error("Require m >= 32, Q >= 1 and 1 < alpha < 9")
    if args.reps is not None and args.reps < 1:
        p.error("Require at least one replicate")
    run(args.m, args.Q, args.alphas, args.reps or (10 if args.m >= 1024 else 20), args.out)
