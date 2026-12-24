"""Audit extracted measurement artifacts without network access or model loads.

python audit.py RAW OUT small.csv medium.csv [more.csv ...] [--partial]

The plan pins revisions, not downloaded weight bytes. We check digest format,
internal consistency and equality across the series, not upstream authenticity.
An invalid/duplicate input stays in checkpoints and matrix_fits, flagged by
source. Means include every individually valid checkpoint once, even for
repeated weights. Correlations use distinct weights, keeping the earliest step
within each trajectory. Any inconsistent evaluation inputs or matrix layout
quarantine the trajectory from correlations. Config hash changes alone are
diagnostic because serialization and metadata can differ. A reported failed
fit is valid data, with no fabricated alpha; scores.build masks it.

Strict mode writes the same reports and exits nonzero for missing, corrupt,
conflicting or incomparable measurements. --partial permits these gaps.
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import scores

WW = "8fcfe6d1b358b790921ea4e2d8050686bf1963d6"
TARGETS = 16384
EST = ("mle", "slope_mp")
BASE = {"K", "Q", "V", "O", "up", "down"}
PLAIN = {"gpt2", "gpt_neox", "bloom", "neelnanda_gelu", "nanochat_gpt", "anvaya"}
GATED = {"llama", "olmo2", "qwen3", "qwen2", "mistral", "gemma", "gemma2", "opensci", "pico_decoder", "smollm3", "olmo3"}
FIT = ["block", "role", "estimator", "M", "N", "effective_rank", "fit_ok", "alpha", "k", "ks", "xmin"]
FLAGS = ["source", "verified", "duplicate_file", "duplicate_weights", "config_changed",
         "inputs_changed", "shape_changed", "comparable", "failure"]
ID = ["family", "model", "step", "revision", "ppl"]
FAIL = ["source", "model", "step", "issue"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def digest(x, n=64):
    return isinstance(x, str) and bool(re.fullmatch("[a-f0-9]{%d}" % n, x))


def verify(d, p):
    """Validate one plan match and return its ordered projection layout."""
    check(p is not None, "unplanned checkpoint")
    if d['model'].startswith('convergent-'):
        check(d.get('rope_theta')==500000, 'incorrect rotary base')
    for key, expected in p.items():
        if key == "bos" and p.get("bosspec") == "cls":
            check(str(d[key]).isdigit(), "unresolved CLS token")
        else:
            check(str(d[key]) == expected, "plan mismatch: " + key)
    check(type(d["step"]) is int and d["step"] >= 0, "invalid step")
    check(d["ww"] == WW, "unexpected WeightWatcher revision")
    check(digest(d["sha"], 40) and digest(d["main"], 40), "invalid Hub revision")
    if d["token_repo"]:
        check(digest(d["token_sha"], 40), "invalid tokenizer revision")
        check(d["tok_source"] == d["token_repo"] + "@" + d["token_sha"] + ":" + d["token_dir"],
              "unexpected tokenizer source")
    for key in ("target_sha", "labels_sha", "tokenizer_sha256", "config_sha256"):
        check(digest(d[key]), "invalid digest: " + key)
    if "merges_sha256" in d:
        check(digest(d["merges_sha256"]), "invalid merges digest")
    check(all(digest(h) for h in d["weights_sha256"].split(",")), "invalid weight digest")
    width = int(d["context"])
    check(d["targets"] == TARGETS and 0 < width < TARGETS and TARGETS % width == 0, "invalid target count/context")
    starts = d["window_starts"]
    nll = d["nll"]
    check(isinstance(starts, list) and isinstance(nll, list) and len(starts) == len(nll) == TARGETS // width,
          "wrong number of windows")
    check(starts[0] == 0 and all(type(x) is int for x in starts) and
          all(b - a > width for a, b in zip(starts, starts[1:])), "overlapping or invalid window starts")
    check(all(finite(x) and x >= 0 for x in nll), "invalid window NLL")
    loss = math.fsum(nll) / TARGETS
    check(finite(d["loss"]) and math.isclose(loss, d["loss"], rel_tol=1e-13), "NLL/loss mismatch")
    check(finite(d["ppl"]) and math.isclose(math.exp(loss), d["ppl"], rel_tol=1e-13), "loss/PPL mismatch")

    arch, depth, fits = d["architecture"], d["blocks"], d["fits"]
    check(arch in PLAIN | GATED, "unsupported architecture")
    roles = BASE if arch in PLAIN else BASE | {"gate"}
    check(type(depth) is int and depth > 0 and isinstance(fits, list) and
          len(fits) == depth * len(roles) * len(EST), "incorrect number of fits")
    expected = {(b, r, e) for b in range(depth) for r in roles for e in EST}
    shapes = {}
    for x in fits:
        b, r, e = x["block"], x["role"], x["estimator"]
        key = (b, r, e)
        check(type(b) is int and key in expected, f"duplicate/unexpected projection {key}")
        expected.remove(key)
        m, n, er = x["M"], x["N"], x["effective_rank"]
        check(type(m) is int and type(n) is int and n >= m > 0 and finite(er) and
              1 - 1e-8 <= er <= m + 1e-7, f"invalid dimensions/rank {key}")
        check(shapes.setdefault((b, r), (m, n, er)) == (m, n, er), f"estimator matrix mismatch {key}")
        check(type(x["fit_ok"]) is bool, f"missing fit flag {key}")
        a, k, ks, xmin = x["alpha"], x["k"], x["ks"], x["xmin"]
        if x["fit_ok"]:
            check(finite(a) and a > 1 and type(k) is int and 0 < k <= m and
                  finite(ks) and 0 <= ks <= 1 + 1e-8 and finite(xmin) and xmin > 0, f"invalid fit {key}")
        else:
            check(all(t is None for t in (a, k, ks, xmin)), f"failed fit carries values {key}")
    check(not expected, "missing projection")
    for b in range(depth):
        for left, right in (("Q", "O"), ("K", "V"), ("up", "down"), ("gate", "up")):
            if left in roles:
                check(shapes[b, left][:2] == shapes[b, right][:2], f"shape mismatch {b} {left}/{right}")
    return arch, tuple((b, r, *v[:2]) for (b, r), v in sorted(shapes.items()))


def table(path, rows, columns):
    data = pd.DataFrame(rows)
    data = data.reindex(columns=list(dict.fromkeys([*columns, *data.columns])))
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    data.to_csv(path, index=False, compression=compression)


def plans(paths):
    planned = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                key = row["model"], int(row["step"])
                check(key not in planned or planned[key] == row, f"contradictory plans for {key}")
                planned[key] = row
    check(planned, "empty plan")
    return planned


def audit(raw, out, paths, partial=False):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    planned = plans(paths)
    models = defaultdict(list)
    for key in planned:
        models[key[0]].append(key)
    records, failures = [], []
    grouped = defaultdict(list)
    worker_errors = {}
    for path in sorted(raw.rglob("*.error.txt")):
        if 'superseded' in path.relative_to(raw).parts:continue
        src = str(path.relative_to(raw))
        name, _, step = path.name.removesuffix(".error.txt").rpartition("_")
        issue = path.read_text(errors="replace").strip().splitlines()[-1:] or ["worker error"]
        failures.append(dict(source=src, model=name, step=step, issue=issue[0][:600]))
        if step.isdigit():
            worker_errors[name, int(step)] = issue[0][:600]
    for path in sorted(raw.rglob("*.json.gz")):
        if 'superseded' in path.relative_to(raw).parts:continue
        src = str(path.relative_to(raw))
        meta = dict.fromkeys(FLAGS, False)
        meta.update(source=src, failure="")
        d = {}
        try:
            with gzip.open(path, "rt") as f:
                obj = json.load(f)
            check(isinstance(obj, dict), "expected a measurement object")
            d = obj
            key = d["model"], d["step"]
            if key in planned:
                grouped[key].append((meta, d))
            layout = verify(d, planned.get(key))
            meta.update(verified=True, layout=layout)
        except Exception as ex:
            meta["failure"] = f"{type(ex).__name__}: {ex}"
            failures.append(dict(source=src, model=d.get("model"), step=d.get("step"), issue=meta["failure"]))
        records.append((meta, d))

    chosen = {}
    for key, records_for_key in grouped.items():
        ok = [(m, d) for m, d in records_for_key if m["verified"]]
        if not ok:
            continue
        if any(d != ok[0][1] for m, d in ok[1:]):
            for m, d in ok:
                m.update(verified=False, failure="conflicting copies")
                failures.append(dict(source=m["source"], model=key[0], step=key[1], issue=m["failure"]))
        else:
            chosen[key] = ok[0]
            for m, d in ok[1:]:
                m["duplicate_file"] = True

    missing = []
    for key, p in planned.items():
        if key not in chosen:
            reason = "; ".join(m["failure"] for m, _ in grouped[key]) or worker_errors.get(key, "no result")
            missing.append(dict(p, failure=reason))

    inventory = []
    for model, keys in models.items():
        p = planned[keys[0]]
        series = [chosen[k] for k in sorted(keys) if k in chosen]
        configs = {d["config_sha256"] for m, d in series}
        targets = {(d["tokenizer_sha256"], d.get("merges_sha256"), d["labels_sha"], d["target_sha"],
                    tuple(d["window_starts"]), int(d["context"]), str(d["bos"])) for m, d in series}
        layouts = {m["layout"] for m, d in series}
        input_change, shape_change = len(targets) > 1, len(layouts) > 1
        consistent = not input_change and not shape_change
        if not consistent:
            issue = "evaluation inputs changed" if input_change else "projection layout changed"
            failures.append(dict(source="", model=model, step="", issue=issue))
        seen, comparable = set(), 0
        for m, d in series:
            weights = d["weights_sha256"]
            repeated = weights in seen
            seen.add(weights)
            use = consistent and not repeated and d["step"] > 0
            comparable += int(use)
            for flags, _ in grouped[model, d["step"]]:
                flags.update(config_changed=len(configs) > 1, inputs_changed=input_change, shape_changed=shape_change,
                             duplicate_weights=repeated, comparable=use and flags is m)
        inventory.append(dict(family=p["family"], model=model, group=p["group"], nominal_M=p["nominal_M"],
                              submitted=len(keys), returned=sum(bool(grouped[k]) for k in keys),
                              verified=len(series), missing=len(keys) - len(series), distinct=len(seen),
                              duplicate_weights=len(series) - len(seen), config_changed=len(configs) > 1,
                              inputs_changed=input_change, shape_changed=shape_change,
                              comparable=comparable, eligible=comparable >= 5,
                              **{e + "_failed": sum(x["estimator"] == e and not x["fit_ok"]
                                                    for _, d in series for x in d["fits"]) for e in EST}))

    checkpoints, matrices, usable, keys = [], [], [], []
    for meta, d in records:
        flags = {k: meta[k] for k in FLAGS}
        base = {k: d.get(k) for k in ID}
        fits = d.get("fits")
        if not isinstance(fits, list):
            fits = []
        ck = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in d.items() if k != "fits"}
        checkpoints.append({**ck, **flags})
        accept = flags["verified"] and not flags["duplicate_file"]
        if accept:
            keys.append({**base, **flags})
        for x in fits:
            fit = x if isinstance(x, dict) else {"invalid_row": json.dumps(x)}
            row = {**fit, **base, **flags}
            matrices.append(row)
            if accept:
                usable.append(row)

    means, _ = scores.build(pd.DataFrame(usable))
    if keys:
        means = means.merge(pd.DataFrame(keys), on=["model", "step", "revision", "ppl"], validate="many_to_one")
        check(len(means) == len(keys) * len(EST) * len(scores.METHODS) * len(scores.SCOPES), "missing means")
        eligible = {r["model"] for r in inventory if r["eligible"]}
        valid = means[means.comparable & means.model.isin(eligible)]
        corr = scores.correlations(valid)
        corr = corr[corr.n >= 5]
    else:
        corr = pd.DataFrame(columns=scores.CORRS)
    table(out / "checkpoints.csv", checkpoints, ID + FLAGS)
    table(out / "inventory.csv", inventory, ["family", "model", "submitted", "returned", "distinct", "comparable"])
    table(out / "matrix_fits.csv.gz", matrices, ID + FIT + FLAGS)
    table(out / "means.csv.gz", means, ["family"] + scores.MEANS + FLAGS)
    table(out / "correlations.csv", corr, scores.CORRS)
    table(out / "missing.csv", missing, [*next(iter(planned.values())), "failure"])
    table(out / "failures.csv", failures, FAIL)
    print(f"Verified {len(chosen)}/{len(planned)} planned checkpoints; {len(missing)} missing; "
          f"{len(failures)} diagnostics; {sum(r['eligible'] for r in inventory)}/{len(inventory)} comparable trajectories.")
    for r in failures[:10]:
        print(r["source"], r["model"], r["step"], r["issue"], file=sys.stderr)
    fatal = missing or any(m["failure"] for m, d in records) or any(r["inputs_changed"] or r["shape_changed"] for r in inventory)
    return int(bool(fatal) and not partial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw")
    parser.add_argument("out")
    parser.add_argument("paths", nargs="+", metavar="PLAN.csv")
    parser.add_argument("--partial", action="store_true")
    sys.exit(audit(**vars(parser.parse_args())))
