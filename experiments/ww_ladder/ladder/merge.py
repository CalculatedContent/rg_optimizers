"""Merge worker tables with bounded memory. A scientific non-fit is not a lost row.

Run with python -m ladder.merge plan.json tables merged. An incomplete run still
produces all the tables, an audit of missing/failed records and a replay list.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import zlib

from .plan import describe, plan

METHODS = ("mle", "slope_mp")
PROBES = ("training_corpus", "wikitext_train", "wikitext_validation", "wikitext_test")
IDENTITY = ("uid", "family", "size_label_m", "repo", "revision", "sha", "seed", "step")
ROW_ID = (*IDENTITY, "matrix_id", "matrix", "kind", "block", "role", "estimator")
FLAGS = ("analysis_complete", "fit_ok", "erg_ok")
INVALID_COLS = (*ROW_ID, *FLAGS, "alpha", "status", "ERG_gap", "analysis_error")


def _csv(row):
    return {k: json.dumps(v, separators=(",", ":"), sort_keys=True) if isinstance(v, (dict, list))
            else v for k, v in row.items()}


def _write(path, rows, keys):
    fields = dict.fromkeys(keys)
    for row in rows:
        fields.update(dict.fromkeys(row))
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(fields))
        out.writeheader()
        out.writerows(_csv(row) for row in rows)


def _read(path, issue):
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as f:
            for index, line in enumerate(f, 1):
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("expected object")
                    yield item
                except (ValueError, UnicodeError) as exc:
                    issue("", f"{path.name} line {index}: {exc}")
    except (OSError, EOFError, zlib.error) as exc:
        issue("", f"{path.name}: {exc}")


def _finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def _valid_probe(p):
    if not isinstance(p, dict) or p.get("error") or p.get("errors"):
        return False
    t, c = p.get("tokens"), p.get("correct")
    if type(t) is not int or t != 16384 or type(c) is not int or not 0 <= c <= t:
        return False
    if not all(_finite(p.get(k)) for k in ("ppl", "nll", "nll_sum")) or p["ppl"] < 1:
        return False
    return (math.isclose(math.log(p["ppl"]), p["nll"], abs_tol=1e-9)
            and math.isclose(p["nll_sum"] / t, p["nll"], abs_tol=1e-9))


def _roles(info):
    if info["family"] == "datadecide":
        raw = ("O", "QKV", "MLP_DOWN", "MLP_FUSED")
        derived = ("Q", "K", "V", "MLP_UP", "MLP_GATE")
    else:
        raw = ("O", "QKV", "MLP_UP", "MLP_DOWN")
        derived = ("Q", "K", "V")
    slots = {("raw", None, "EMBED"), ("raw", None, "HEAD")}
    for block in range(info["depth"]):
        slots.update(("raw", block, role) for role in raw)
        slots.update(("derived", block, role) for role in derived)
    return slots


def _row_error(row):
    if row.get("analysis_complete") is not True or row.get("analysis_error"):
        return str(row.get("analysis_error") or "analysis incomplete")
    if any(type(row.get(k)) is not bool for k in FLAGS):
        return "missing status flags"
    if any(row.get(k, True) is not True for k in ("traps_ok", "vectors_ok", "mp_ok", "random_ok")):
        return "failed diagnostics"
    traps = row.get("num_traps")
    if not _finite(traps) or traps < 0 or int(traps) != traps:
        return "invalid trap count"
    if row["fit_ok"] and (not _finite(row.get("alpha")) or row["alpha"] <= 1
                          or row.get("status", "success") != "success"):
        return "invalid alpha flagged as valid"
    if row["erg_ok"] and (not row["fit_ok"] or not _finite(row.get("ERG_gap"))):
        return "invalid ERG_gap flagged as valid"
    return None


def _summarize(info, record, pairs, issue):
    uid = info["uid"]
    n = info["expected_raw"] + info["expected_derived"]
    out = dict(info)
    if record is None:
        issue(uid, "missing checkpoint")
        record = {}
    else:
        if record.get("complete") is not True or record.get("error") or record.get("errors"):
            issue(uid, "worker reported incomplete checkpoint")
        if record.get("matrix_count") != n or record.get("pair_count") != n:
            issue(uid, "worker matrix or pair count mismatch")
    ppl = record.get("ppl") or {}
    if not isinstance(ppl, dict):
        ppl = {}
    out["probes_ok"] = 0
    for probe in PROBES:
        p = ppl.get(probe)
        valid = _valid_probe(p)
        if valid:
            out["probes_ok"] += 1
        elif record:
            issue(uid, f"missing or inconsistent probe {probe}")
        for field in ("nll", "nll_sum", "ppl", "tokens", "correct"):
            out[f"{probe}_{field}"] = p.get(field) if isinstance(p, dict) else None
        out[f"{probe}_accuracy"] = p["correct"] / p["tokens"] if valid else None

    valid_pairs = []
    missing = []
    seen_names, slots = set(), _roles(info)
    for index in range(n):
        group = pairs.get(index, {})
        if not all(group.get(m) for m in METHODS):
            missing.append(index)
            continue
        a, b = (group[m] for m in METHODS)
        if any(a.get(k) != b.get(k) for k in ("matrix", "kind", "role", "block",
                                               "permutation_seed", "num_traps")):
            issue(uid, f"matrix {index} inconsistent estimator pair")
            continue
        name = a.get("matrix")
        slot = (a.get("kind"), a.get("block"), a.get("role"))
        if (not isinstance(name, str) or not name or name in seen_names
                or not isinstance(slot[0], str) or not isinstance(slot[2], str)
                or slot[1] is not None and type(slot[1]) is not int or slot not in slots):
            issue(uid, f"matrix {index} duplicate name or unexpected role {slot}")
            continue
        seen_names.add(name)
        slots.remove(slot)
        for tag, row in group.items():
            problem = _row_error(row)
            if problem:
                issue(uid, f"matrix {index} {tag}: {problem}")
                break
        else:
            valid_pairs.append(group)
    if missing and (record or pairs):
        issue(uid, "missing or duplicate estimator pairs for IDs " + ",".join(map(str, missing)))
    out["expected_pairs"] = n
    out["verified_pairs"] = len(valid_pairs)
    out["coverage"] = len(valid_pairs) / n
    for kind in ("raw", "derived", "K", "Q"):
        key = "kind" if kind in ("raw","derived") else "role"
        subset = [g for g in valid_pairs if g["mle"][key] == kind]
        size = info["expected_"+kind] if key == "kind" else info["depth"]
        out[kind+"_verified_pairs"] = len(subset)
        # One count per physical raw matrix or derived projection. Never add both sets.
        out[kind+"_traps"] = (sum(int(g["mle"]["num_traps"]) for g in subset)
                              if len(subset) == size else None)
        for tag in METHODS:
            prefix = kind + "_" + tag + "_"
            alphas = [g[tag]["alpha"] for g in subset if g[tag]["fit_ok"]]
            out[prefix+"valid_fits"] = len(alphas)
            out[prefix+"valid_erg"] = sum(g[tag]["erg_ok"] for g in subset)
            out[prefix+"mean_alpha"] = math.fsum(alphas)/len(alphas) if alphas else None
    return out


def merge(jobs, tables, dest):
    tables, dest = Path(tables), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    full = plan()
    if not jobs or not isinstance(jobs, dict) or any(
            key not in full or full[key] != rows for key, rows in jobs.items()):
        raise ValueError("Expected full plan or exact subset of pinned shards")
    gaps, broken, reports, checkpoints, row_files = [], set(), [], [], []
    fields = set(ROW_ID)
    total_rows = total_invalid = 0

    with (dest/"invalid-estimates.csv").open("w",newline="",encoding="utf-8") as f:
        invalid = csv.DictWriter(f, fieldnames=INVALID_COLS)
        invalid.writeheader()
        for shard, planned in jobs.items():
            folder = tables / shard
            expected = {r["uid"]:r for r in map(describe, planned)}
            verified = {}
            indexed = collections.defaultdict(lambda: collections.defaultdict(dict))
            bad = set()

            def issue(uid, reason):
                gaps.append(dict(shard=shard,uid=uid,issue=reason))
                broken.add(shard)
                bad.add(uid)

            def identify(row):
                uid = row.get("uid")
                if not isinstance(uid, str) or uid not in expected:
                    issue("", f"unexpected checkpoint {uid!r}")
                    return None
                if any(k not in row or row[k] != v for k,v in expected[uid].items()):
                    issue(uid, "checkpoint metadata mismatch")
                    return None
                return uid

            for row in _read(folder/"checkpoints.jsonl", issue):
                uid = identify(row)
                if uid is None:
                    continue
                if uid in verified:
                    issue(uid, "duplicate checkpoint")
                    verified[uid] = None
                else:
                    verified[uid] = row
            path = folder/"rows.jsonl.gz"
            row_files.append(path)
            for row in _read(path, issue):
                fields.update(row)
                total_rows += 1
                if any(row.get(k) is not True for k in FLAGS) or _row_error(row):
                    invalid.writerow(_csv({k:row.get(k) for k in INVALID_COLS}))
                    total_invalid += 1
                uid = identify(row)
                if uid is None:
                    continue
                i, method = row.get("matrix_id"), row.get("estimator")
                n = expected[uid]["expected_raw"] + expected[uid]["expected_derived"]
                if type(i) is not int or not 0 <= i < n or method not in METHODS:
                    issue(uid,f"unknown matrix ID or estimator {i!r} {method!r}")
                    continue
                pair = indexed[uid][i]
                if method in pair:
                    issue(uid, f"duplicate {i} {method}")
                    pair[method] = None
                else:
                    pair[method] = row
            for uid, info in expected.items():
                record = verified.get(uid)
                report = _summarize(info, record, indexed[uid], issue)
                report.update(shard=shard, checked_complete=(uid not in bad and "" not in bad))
                reports.append(report)
                raw = {k:v for k,v in (record or {}).items() if k != "ppl"}
                checkpoints.append({**raw, **report})
            del indexed

    # The complete field union is known now. Re-read one line at a time so the
    # resulting table fits even when the JSONL exceeds available memory.
    with gzip.open(dest/"all-metrics.csv.gz","wt",newline="",encoding="utf-8",compresslevel=3) as f:
        writer = csv.DictWriter(f,fieldnames=[*ROW_ID,*sorted(fields-set(ROW_ID))])
        writer.writeheader()
        for path in row_files:
            for row in _read(path, lambda *_: None):  # input faults recorded during the first pass
                writer.writerow(_csv(row))

    _write(dest/"checkpoints.csv", checkpoints, IDENTITY)
    _write(dest/"checkpoint-summary.csv", reports, IDENTITY)
    _write(dest/"gaps.csv", gaps, ("shard","uid","issue"))
    summary = dict(
        complete=not broken,
        scope="full" if len(jobs) == len(full) else "subset",
        expected_shards=len(jobs), broken_shards=len(broken),
        expected_checkpoints=len(reports),
        complete_checkpoints=sum(r["checked_complete"] for r in reports),
        expected_pairs=sum(r["expected_pairs"] for r in reports),
        verified_pairs=sum(r["verified_pairs"] for r in reports),
        estimator_rows=total_rows, invalid_estimate_rows=total_invalid,
        valid_probes=sum(r["probes_ok"] for r in reports),
        gap_count=len(gaps),
    )
    for k in ("raw","derived"):
        summary[k] = dict(expected_pairs=sum(r["expected_"+k] for r in reports),
                          verified_pairs=sum(r[k+"_verified_pairs"] for r in reports))
        for method in METHODS:
            for metric in ("valid_fits","valid_erg"):
                label = method + "_" + metric
                summary[k][label] = sum(r[k+"_"+label] for r in reports)
    (dest/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (dest/"replay.json").write_text(json.dumps([s for s in jobs if s in broken])+"\n")
    return summary


if __name__ == "__main__":
    _, manifest, tables, dest = sys.argv
    report = merge(json.loads(Path(manifest).read_text()), tables, dest)
    print(json.dumps(report,indent=2))
    sys.exit(0 if report["complete"] else 1)
