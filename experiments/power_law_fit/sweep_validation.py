"""Frozen coverage and row checks for the paired December 10 sweep.

Check completeness independently of the fit code. A reported inconclusive fit
is a valid observation. A missing fit or failed evaluation is not.
"""
from hashlib import sha256
from itertools import product
from math import isclose, isfinite


SHAPES = ((64, 64), (128, 128), (128, 256), (100, 300), (64, 512),
          (300, 784), (128, 1024))
NULLS = ("pure_mp", "lognormal", "spike_only", "nonpareto_covariance")
SIGNALS = ("overlap", "separated", "deep_overlap", "smooth", "finite",
           "finger", "collapse", "additive_matrix", "covariance")
ALPHAS = (1.4, 1.7, 1.95, 2.0, 2.05, 2.3, 3.0, 4.0)
VARIANTS = ("m3_qk", "m3_full", "realformer", "bounded_streams", "qk_projection_mix")
GPT = ["transformer.wte.weight", "transformer.wpe.weight"] + [
    f"transformer.h.{layer}.{suffix}" for layer in range(4)
    for suffix in ("attn.c_attn.weight.Q", "attn.c_attn.weight.K",
                   "attn.c_attn.weight.V", "attn.c_proj.weight",
                   "mlp.c_fc.weight", "mlp.c_proj.weight")
]


def expected():
    """Map every artifact to its exact IDs, including empty hash partitions."""
    plan = {}
    for (m, n), case in product(SHAPES, NULLS + SIGNALS):
        tag = f"{m}x{n}-{case}"
        plan[f"comp-syn-{tag}"] = {
            f"{split}:{seed}:{case}:{alpha}:{trial}:{m}x{n}"
            for split, seed in (("calibration", 41221), ("holdout", 141221))
            for alpha in ((None,) if case in NULLS else ALPHAS)
            for trial in range(3)
        }

    def cohort(name, shards, paths, matrices):
        buckets = [set() for _ in range(shards)]
        for path, matrix in product(paths, matrices):
            key = f"{path}|{matrix}"
            i = int.from_bytes(sha256(key.encode()).digest(), "big") % shards
            buckets[i].add(f"{name}|{key}")
        for i, ids in enumerate(buckets):
            plan[f"comp-real-{name}-{i}"] = ids

    cohort("sgdm-five", 48, (f"seed_{seed}/{label}.npz" for seed in range(1340, 1345)
                             for label in ("initial", "early", "final")), GPT)
    for factor in (1, 2, 4, 8, 16, 32):
        cohort(f"setol-LR-{factor}", 6,
               (f"LR_{factor}/seed_{seed}/{label}.npz" for seed in range(5)
                for label in ("initial", "final")), ("0.weight", "2.weight", "4.weight"))
    for variant in VARIANTS:
        cohort("joint-mp-tail-input-" + variant, 16,
               ("initial.npz", "best.npz", "endpoint.npz"), GPT)
    return plan


METHODS = {"MLE"}
for family in ("mp", "sharp", "soft", "finite", "lognormal"):
    geometries = (("original", "effective") if family == "mp" else
                  ("original", "one_sided", "two_sided", "effective"))
    METHODS.update("grid:" + "__".join(parts) for parts in product(
        [family], geometries, ("free", "anchor"), ("cdf_spacing", "survival_slope")))
METHODS.update("distinct:" + name for name in """
    pareto_ks mp_null sharp_joint soft_joint finite_joint finger_joint
    density_slope density_curvature mp_subtract two_ended deflate_one deflate_two
    em_posterior max_spacing localization multiplicative_scale multiplicative_matrix
    tempered three_component four_component lognormal_alt
""".split())
METHODS.update("evt:" + name for name in """
    el_karoui_minimax el_karoui_regularized quest_quantile_inverse silverstein_density
    two_sided_covariance hill_bias_reduced pickands dekkers_einmahl_de_haan
    generalized_pareto truncated_pareto_mle anderson_darling bayesian_changepoint
    spline_log_density pareto_ks mp_null
""".split())

CONTROL = ("original", None)
CONTROLS = (CONTROL,) + tuple(("entry_shuffle", i) for i in range(8))


def _check_scores(row, prefix, rank, metrics, baseline):
    if row.get(prefix + "functional_status") != "ok" or row.get(prefix + "functional_rank") != rank:
        raise ValueError(f"{prefix}inference missing, failed or wrong rank")
    for key in metrics:
        name = prefix + key
        value, base, delta = (row[name + suffix] for suffix in ("", "_base", "_delta"))
        if not (isfinite(value) and isfinite(base) and isfinite(delta)):
            raise ValueError(f"nonfinite score in {name}")
        if not isclose(value - base, delta, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f"inconsistent delta in {name}")
        if not isclose(baseline.setdefault(key, base), base, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f"inconsistent baseline in {name}")


def validate(rows):
    """Raise ValueError for an incomplete or inconsistent single-matrix block."""
    if not rows:
        raise ValueError("empty matrix block")
    try:
        first = rows[0]
        mid, cohort = first["matrix_id"], first["cohort"]
        m, n = first["original_M"], first["original_N"]
        synthetic = cohort == "synthetic"
        controls = (CONTROL,) if synthetic else CONTROLS
        groups = {key: set() for key in product(controls, (0, 1))}
        if len(rows) != len(groups) * len(METHODS):
            raise ValueError(f"{mid}: unexpected row count {len(rows)}")
        scores = ("accuracy", "nll") if cohort.startswith("setol-LR-") else ("accuracy", "nll", "ppl")
        metrics = [f"{split}_{score}" for split, score in product(("train", "validation", "test"), scores)]
        baseline = {}
        for row in rows:
            method, omit = row["method"], row["omit_top"]
            control = (row["control"], row.get("shuffle"))
            group = groups[control, omit]
            if method not in METHODS or method in group:
                raise ValueError(f"{mid}: duplicate or unexpected method {method} in {control}, omit={omit}")
            group.add(method)
            if (row["matrix_id"] != mid or row["cohort"] != cohort or
                    (row["original_M"], row["original_N"], row["fit_M"], row["fit_N"]) != (m, n, m-omit, n)):
                raise ValueError(f"{mid}: inconsistent identity or dimensions")
            if synthetic:
                alpha = row.get("truth_signal_alpha", row.get("truth_population_alpha", row["truth_alpha"]))
                actual = f"{row['split']}:{row['seed']}:{row['case']}:{alpha}:{row['trial']}:{m}x{n}"
            else:
                actual = f"{cohort}|{row['checkpoint']}|{row['matrix']}"
            if actual != mid:
                raise ValueError(f"{mid}: metadata does not match ID")
            status, rank, ids = row["status"], row["selected_rank"], row["intervention_indices"]
            if (not status or rank != len(ids) or len(set(ids)) != rank or
                    any(type(i) is not int or not omit <= i < m for i in ids)):
                raise ValueError(f"{mid}: missing status or inconsistent intervention for {method}")
            if any(k.endswith("functional_status") and v == "error" for k, v in row.items()):
                raise ValueError(f"{mid}: failed inference for {method}")
            if synthetic or control != CONTROL:
                continue
            if method == "MLE" and m - omit >= 10 and (status != "ok" or not rank):
                raise ValueError(f"{mid}: missing eligible MLE, omit={omit}")
            if status != "ok" or not rank:
                if row.get("functional_status") != "unsupported_or_unresolved":
                    raise ValueError(f"{mid}: unexpected inference status for {method}")
                continue
            _check_scores(row, "", rank, metrics, baseline)
            if omit:
                _check_scores(row, "retain_top_", rank+1, metrics, baseline)
            for prefix, factor in (("rank_minus_", .9), ("rank_plus_", 1.1)):
                nearby = max(1, min(m-omit, round(rank*factor)))
                _check_scores(row, prefix, nearby, metrics, baseline)
        if any(methods != METHODS for methods in groups.values()):
            raise ValueError(f"{mid}: missing method, omission or control")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed matrix row: {exc}") from exc
