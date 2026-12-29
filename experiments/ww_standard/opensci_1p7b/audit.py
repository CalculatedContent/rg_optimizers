"""Verify one Open-Sci 1.7B trajectory and compute the C4-compatible analysis.

The caller verifies transfer checksums and supplies a frozen plan plus extracted
checkpoint directories. This module reads only those local files. It does not
fetch weights, rerun fits, write files or change the supplied plan.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


WW = "1bdc370e446a772f0c77f62ea8905817bab9ccc9"
EST = {"MLE": "ww", "Slope-MP": "sharp_mp"}
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
TARGET = "6ef96c9bc5a648c4c05128d58cbc20fe565aa0cda605ea6667df47d9da05a8d5"
LABELS = "939842e7f4d1d5289aa134a89817f1548d740510248645647fb2928d74743612"
# Fixed positions from the C4 WikiText-2 raw test probe, 64 disjoint windows.
STARTS = np.linspace(0, 288473, 64, dtype=int).tolist()
ROLES = ("K", "Q", "V", "O", "up", "gate", "down")
SCOPES = {r: (r,) for r in (*ROLES, "token_embedding")}
SCOPES.update({"K+Q": ("K", "Q"), "projections": ROLES, "native": (*ROLES, "token_embedding")})


def _require(value, message):
    if not value:
        raise ValueError(message)


def _inventory():
    """Expected native tensor shapes and aliases derived from the local adapter."""
    spec = {(-1, "token_embedding"): ((50304, 2048), ("lm_head.weight", "model.embed_tokens.weight"))}
    for b in range(24):
        for role in ROLES:
            module = "self_attn" if role in ("K", "Q", "V", "O") else "mlp"
            name = f"model.layers.{b}.{module}.{role.lower()}_proj.weight"
            shape = {"up": (8192, 2048), "gate": (8192, 2048), "down": (2048, 8192)}.get(role, (2048, 2048))
            spec[b, role] = (shape, (name,))
    return spec


def _check_record(pin, rec):
    r = rec["checkpoint"]
    _require(rec["preflight"] == "passed", f"test preflight did not pass: {rec.get('issues')}")
    _require(rec["ww_commit"] == WW and rec["ww_version"] == "0.9.5"
             and rec["ww_estimators"] == EST and rec["ww_fit_mode"] == "shared_spectrum",
             "WeightWatcher protocol mismatch")
    for field in ("repo", "sha", "expected_lfs", "step", "tag", "unit", "model", "family"):
        _require(r[field] == pin[field], f"changed pin {field}")
    _require(r["architecture"] == "opensci" and int(r["context"]) == int(pin["context"]) == 256,
             "wrong architecture or evaluation context")
    _require(re.fullmatch("[0-9a-f]{40}", r["sha"]) and r["revision"] == r["sha"], "revision mismatch")
    for k in ("tensor_sha256", "weights_sha256", "config_sha256"):
        _require(re.fullmatch("[0-9a-f]{64}", r[k]), f"invalid {k}")
    _require(r["weights_sha256"] == pin["expected_lfs"], "weight digest mismatch")
    _require(r["tokenizer_sha256"] == TOKENIZER, "tokenizer digest mismatch")
    _require(r["parameter_count"]==1714377728 and r["config_blob"]==pin["config_blob"] and
             r["publisher_iteration"] == ("iter_0072661" if pin["tag"]=="main" else pin["tag"]),
             "parameter count, config or iteration mismatch")
    s = rec["scores"]["test"]
    _require(s["target_sha"] == TARGET and s["labels_sha"] == LABELS and s["window_starts"] == STARTS,
             "changed test inputs or labels")
    _require(len(s["nll"]) == 64 and s["targets"] == 16384
             and all(math.isfinite(x) and x >= 0 for x in s["nll"]), "invalid window losses")
    loss = math.fsum(s["nll"]) / 16384
    ppl = math.exp(loss)
    _require(math.isclose(s["loss"], loss, rel_tol=1e-12) and math.isclose(s["ppl"], ppl, rel_tol=1e-12),
             "test score differs from window losses")
    return loss, ppl


def _check_matrices(rec, df):
    r = rec["checkpoint"]
    expected = _inventory()
    actual = Counter((m["block"], m["role"], m["scope"], tuple(m["shape"]), tuple(json.loads(m["names"])))
                     for m in r["matrix_inventory"])
    _require(actual == Counter((b, role, "native", shape, names)
                               for (b, role), (shape, names) in expected.items()),
             "unexpected native inventory, shape or tied aliases")
    _require(rec["rows"] == len(df) == 2 * len(expected), "incomplete raw rows")
    _require(set(df.ww_svd_method) == {"fast"} and set(df.ww_svd_backend) == {"cpu"},
             "expected the CPU fast solver")
    for k in ("family", "model", "nominal_M", "step", "sha", "unit"):
        v = df["run_" + k]
        _require(v.isna().all() if r[k] is None else set(v) == {r[k]}, f"matrix identity {k}")
    # The shared spectrum, trap count and Gram rank must agree between estimators.
    pairs = Counter()
    shared = {}
    for x in df.itertuples(index=False):
        b, role = x.ww_block, x.ww_role
        shape, aliases = expected[b, role]
        _require(x.ww_scope == "native" and tuple(json.loads(x.ww_names)) == aliases, "matrix aliases")
        _require((x.M, x.N) == tuple(sorted(shape)) and x.original_rank == x.num_evals == min(shape),
                 f"incomplete spectrum in {b}/{role}")
        seed = int(hashlib.sha256(f"{b}/{role}".encode()).hexdigest()[:8], 16)
        _require(x.ww_seed == seed, f"randomized control seed in {b}/{role}")
        rank = x.gram_effective_rank
        _require(math.isfinite(rank) and 0 < rank <= x.M + 1e-8 and rank == x.energy_effective_rank,
                 f"invalid Gram effective rank in {b}/{role}")
        traps = x.num_traps
        _require(math.isfinite(traps) and 0 <= traps <= x.M and traps == int(traps), "invalid trap count")
        _require(shared.setdefault((b, role), (rank, traps)) == (rank, traps), "inconsistent shared diagnostics")
        pairs[b, role, x.ww_estimator] += 1
    _require(pairs == Counter((b, role, e) for b, role in expected for e in EST),
             "missing or duplicate matrix/estimator pair")
    # Negative gaps are allowed. An absent gap does not invalidate a successful alpha.
    mp = df.ww_estimator.eq("Slope-MP")
    _require(np.array_equal(df.loc[mp, "ERG_gap"], df.loc[mp, "ERG_gap_new"], equal_nan=True),
             "Slope-MP primary gap mismatch")
    for suffix in ("", "_old", "_new"):
        gap = df["ERG_gap" + suffix]
        spikes = df["num_ERG_spikes" + suffix]
        _require(np.array_equal(gap, spikes - df.num_pl_spikes, equal_nan=True),
                 f"inconsistent ERG_gap{suffix}")
    valid = df.status.eq("success") & np.isfinite(df.alpha) & (df.alpha > 1)
    flags = df.ww_error.fillna("").ne("")
    _require((flags | (valid & np.isfinite(df.ERG_gap))).all(), "unflagged fit or ERG failure")
    n = int(flags.sum())
    _require(rec["issues"] == ([f"{n} matrix/estimator rows flagged"] if n else []),
             f"unexpected issues: {rec['issues']}")
    return n


def _weighted(frame):
    if frame.empty:
        return np.nan
    w = frame.gram_effective_rank
    return math.fsum(frame.alpha * w) / math.fsum(w)


def _summaries(df, n_steps):
    # Keep the C4 comparison based on successful, finite alpha estimates only.
    # The fixed subsample is defined separately for the two estimators.
    df["fit_ok"] = df.status.eq("success") & np.isfinite(df.alpha) & (df.alpha > 1)
    df["weight_ok"] = df.fit_ok & np.isfinite(df.gram_effective_rank) & (df.gram_effective_rank > 0)
    df["plot"] = df.step.gt(df.step.min()).fillna(False).astype(bool)
    df["matrix_id"] = df.ww_role + "_" + df.ww_block.astype(str)
    keys = [df.ww_estimator, df.matrix_id]
    df["constant"] = (df["plot"] & df.weight_ok).groupby(keys).transform("sum").eq(n_steps)
    stats = []
    for (tag, estimator), group in df.groupby(["tag", "ww_estimator"]):
        first = group.iloc[0]
        for scope, roles in SCOPES.items():
            rows = group[group.ww_role.isin(roles)]
            valid = rows[rows.fit_ok]
            weighted = rows[rows.weight_ok]
            common = weighted[weighted.constant]
            q = valid.alpha.quantile([.25, .75])
            stats.append(dict(tag=tag, step=first.step, estimator=estimator, scope=scope,
                              ppl=first.test_ppl, loss=first.test_loss,
                              expected=len(rows), valid=len(valid), weighted_valid=len(weighted),
                              mean=valid.alpha.mean(), gram_weighted=_weighted(weighted),
                              sd=valid.alpha.std(), layer_q25=q.iloc[0], layer_q75=q.iloc[1],
                              fixed_n=len(common), fixed_weighted=_weighted(common),
                              traps=rows.num_traps.sum()))
    means = pd.DataFrame(stats).sort_values(["step", "estimator", "scope"], ignore_index=True)
    means["step"] = means.step.astype("Int64")
    plotted = means[means.step.gt(means.step.min())]
    trends = []
    for (estimator, scope), g in plotted.groupby(["estimator", "scope"]):
        _require(len(g) == n_steps, "missing plotted step")
        row = dict(estimator=estimator, scope=scope, start=g.gram_weighted.iloc[0],
                   end=g.gram_weighted.iloc[-1], min_valid=g.weighted_valid.min(),
                   max_valid=g.weighted_valid.max(), fixed_n=g.fixed_n.min())
        for col in ("mean", "gram_weighted", "fixed_weighted"):
            v = g.dropna(subset=[col, "ppl"])
            row["n_" + col] = len(v)
            row["rho_" + col] = (spearmanr(v[col], v.ppl).statistic
                                 if len(v) > 2 and v[col].nunique() > 1 and v.ppl.nunique() > 1 else np.nan)
        trends.append(row)
    return means, pd.DataFrame(trends)


def audit(rows, root):
    """Read campaign worker folders in plan order. Return scores, matrices, means and trends.

    Missing or corrupted data raise an error. Estimator failures and diagnostic
    gaps remain in the raw records and contribute to the checkpoint flag count.
    Only numbered steps after the earliest save enter trends and fixed coverage.
    """
    root = Path(root)
    rows = list(rows)
    steps = [p["step"] for p in rows if p["step"] is not None]
    _require(len({p["repo"] for p in rows}) == 1 and len(steps) >= 2 and len(set(steps)) == len(steps),
             "expected one training run with distinct numbered steps")
    _require(len({p["tag"] for p in rows}) == len(rows) and len({p["sha"] for p in rows}) == len(rows),
             "duplicate tags or revisions")
    scores, frames, tensors = [], [], set()
    for i, pin in enumerate(rows):
        folder = root / str(i)
        try:
            rec = json.loads((folder / "record.json").read_text(encoding="utf-8"))
            loss, ppl = _check_record(pin, rec)
            r = rec["checkpoint"]
            digest = r["tensor_sha256"]
            _require(digest not in tensors, "duplicate tensor_sha256")
            tensors.add(digest)
            raw = pd.read_parquet(folder / "metrics.parquet")
            flags = _check_matrices(rec, raw)
        except Exception as exc:
            raise ValueError(f"Audit failed at {folder} ({pin['tag']}): {exc}") from exc
        scores.append(dict(tag=r["tag"], step=r["step"], revision=r["sha"], tensor_sha256=digest,
                           test_loss=loss, test_ppl=ppl, flags=flags))
        frames.append(raw.assign(tag=r["tag"], step=r["step"], test_ppl=ppl,
                                 revision=r["sha"], test_loss=loss))
    scores = pd.DataFrame(scores)
    scores["step"] = scores.step.astype("Int64")
    df = pd.concat(frames, ignore_index=True)
    df["step"] = df.step.astype("Int64")
    means, trends = _summaries(df, len(steps) - 1)
    front = ["ww_block", "ww_role", "ww_estimator", "alpha", "gram_effective_rank", "status", "ww_error",
             "num_traps", "ERG_gap", "D", "xmin", "xmax", "tag", "step", "test_ppl"]
    tail = ["fit_ok", "weight_ok", "plot", "matrix_id", "constant", "revision", "test_loss"]
    columns = front + [k for k in df if k not in front + tail] + tail
    matrices = df[columns].sort_values(["step", "ww_block", "ww_role", "ww_estimator"], ignore_index=True)
    return scores, matrices, means, trends
