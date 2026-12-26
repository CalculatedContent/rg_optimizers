"""Offline status from checked-in plans and extracted Actions record/Parquet pairs.

Run with Python 3.12 and pyarrow. The raw directory contains RUNID-ATTEMPT/N
checkpoint folders. Missing indices are allowed. Keep all original attempts.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

GH = "https://github.com/CalculatedContent/rg_optimizers"
ROOT = "experiments/ww_standard"
WW = "8fcfe6d1b358b790921ea4e2d8050686bf1963d6"
PAIR = {"MLE", "Slope-MP"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(c):
    return c["repo"], c["sha"], int(c["step"])


def checked_test(record):
    test = record["scores"]["test"]
    width = int(record["checkpoint"]["context"])
    values, starts = test["nll"], test["window_starts"]
    if (test["targets"] != 16384 or len(values) * width != 16384 or len(starts) != len(values)
            or any(not math.isfinite(v) or v < 0 for v in values)
            or any(type(i) != int or i < 0 for i in starts)
            or any(b - a <= width for a, b in zip(starts, starts[1:]))
            or any(not re.fullmatch("[0-9a-f]{64}", test[k]) for k in ("labels_sha", "target_sha"))):
        raise ValueError("Invalid test coverage or digest")
    loss = math.fsum(values) / 16384
    if (not math.isfinite(test["ppl"]) or not math.isclose(loss, test["loss"])
            or not math.isclose(math.exp(loss), test["ppl"])):
        raise ValueError("Test perplexity disagrees with saved window losses")
    return test["ppl"]


def matrix_check(path, c, count):
    columns = ["run_sha", "run_model", "run_step", "ww_block", "ww_role", "ww_estimator", "ww_error"]
    if "matrix_inventory" in c:
        columns += ["ww_names", "ww_scope"]
    data = pq.read_table(path, columns=columns).to_pydict()
    if "matrix_inventory" in c:
        from inventory import check_inventory
        check_inventory(c, data)
    if (len(data["ww_role"]) != count or set(data["run_sha"]) != {c["sha"]}
            or set(data["run_step"]) != {int(c["step"])} or set(data["run_model"]) != {c["model"]}):
        raise ValueError("Matrix identity or row count mismatch")
    roles = Counter(zip(data["ww_block"], data["ww_role"], data["ww_estimator"]))
    if (len(roles) != count or set(data["ww_estimator"]) != PAIR
            or any((block, role, e) not in roles for block, role, _ in roles for e in PAIR)):
        raise ValueError("Unpaired or repeated projection rows")
    return Counter(s for s in data["ww_error"] if s)


def inspect(path, row, source, identity):
    rec = json.loads(path.read_text())
    c = rec["checkpoint"]
    if key(c) != key(row) or any(str(c[k]) != str(row[k]) for k in ("model","family","context","unit")):
        raise ValueError(f"Checkpoint mismatch at {path}")
    if rec["ww_commit"] != WW or (source.get("commit") and source["commit"] != rec["code"]):
        raise ValueError(f"Wrong measurement revision at {path}")
    notes = [s for s in rec.get("issues", []) if s != "train source missing"
             and not re.fullmatch(r"\d+ matrix/estimator rows flagged", s)]
    if c.get("native_error") and "vocab.json" in c["native_error"]:
        notes.insert(0, "Tokenizer vocabulary missing at pinned revision")
    digest = c.get("weights_sha256")
    reuse = c.get("reuse_from", "")
    if not digest:
        notes.append("No recorded weight digest")
    elif c.get("expected_lfs") and c["expected_lfs"] != digest:
        if rec.get("rows") or rec.get("scores"):
            raise ValueError(f"Unexpected weight digest at {path}")
        notes.append("Rejected weight digest mismatch")
    ppl, table, flags = None, 0, Counter()
    if rec.get("scores", {}).get("test"):
        try:
            ppl = checked_test(rec)
            s = rec["scores"]["test"]
            signature = (s["target_sha"], s["labels_sha"], c.get("tokenizer_sha256"))
            if identity.setdefault((c["family"],c["model"]), signature) != signature:
                notes.append("Different test inputs or tokenizer within model")
        except (ValueError, KeyError, TypeError, OverflowError) as ex:
            notes.append("Invalid test record " + str(ex))
    if rec.get("rows"):
        try:
            flags = matrix_check(path.parent/"metrics.parquet", c, rec["rows"])
            table = rec["rows"]
        except (OSError, ValueError, KeyError) as ex:
            notes.append("Unverified matrices " + str(ex))
    if not notes and ((not table and not reuse) or not ppl):
        notes.append("Missing matrix table" if not table else "Missing test score")
    return dict(folder=path.parent.parent.name, index=path.parent.name, code=rec["code"],
                ppl=ppl, rows=table, inventory_checked=bool(table and "matrix_inventory" in c), flags=flags, reason=" | ".join(" ".join(s.split())[:320] for s in notes),
                preflight=rec.get("preflight","legacy"), digest=digest, reuse=reuse,
                expected=c.get("expected_lfs", ""), reused=False)


def attach_spectra(record, history):
    """Attach paired matrices only if identity, original source and all digests agree."""
    ref = record["reuse"]
    if not ref or record["ppl"] is None:
        return record
    match = [r for r in history if r["folder"] + "/" + r["index"] == ref]
    if len(match) != 1:
        raise ValueError("No unique matching checkpoint for " + ref)
    source = match[0]
    if (record["preflight"] != "passed" or record["rows"] or source["reused"]
            or not source["rows"] or not source["digest"]
            or source["digest"] != record["expected"] or source["digest"] != record["digest"]):
        raise ValueError("Unverified spectrum reuse for " + ref)
    # Keep any original projection warning attached to a now-scored checkpoint.
    warnings = [record["reason"]]
    if "Incomplete or duplicate projection layout" in source["reason"]:
        warnings.append("Incomplete or duplicate projection layout")
    return dict(record, rows=source["rows"], flags=source["flags"], reused=True,
                reason=" | ".join(x for x in warnings if x))


def compact(values):
    return " ".join(dict.fromkeys(str(v) for v in values if v != ""))


def missing_reason(record):
    reason = record["reason"].lower()
    if "tokenizer vocabulary" in reason or "no compatible tokenizer" in reason:
        return "missing tokenizer files"
    if "projection-only" in reason or "no verified tokenizer" in reason:
        return "no validated forward pass or tokenizer"
    if any(s in reason for s in ("size mismatch","missing_keys","unexpected_keys","mismatched_keys")):
        return "incompatible checkpoint layout"
    if "no recognized projections" in reason:
        return "unrecognized projections"
    if record["ppl"]:
        return "missing or invalid matrix results"
    return "other loading or scoring problems"


def coverage(records):
    return dict(records=len(records), both=sum(bool(r["ppl"] and r["rows"]) for r in records),
                matrices_no_test=sum(bool(r["rows"] and not r["ppl"]) for r in records),
                test_no_matrices=sum(bool(r["ppl"] and not r["rows"]) for r in records),
                neither=sum(not r["ppl"] and not r["rows"] for r in records),
                matrix_rows=sum(r["rows"] for r in records),
                inventory_checked=sum(r["inventory_checked"] for r in records),
                checkpoints_with_flags=sum(bool(r["flags"]) for r in records),
                flagged_rows=sum(sum(r["flags"].values()) for r in records),
                skipped=sum(r["preflight"]=="skipped" for r in records))


def main(a):
    a.out.mkdir(exist_ok=True, parents=True)
    original = read_csv(a.plans/"runs.csv")
    newer = read_csv(a.restart) if a.restart else []
    all_rows, history, restart = {}, defaultdict(list), {}
    states_path = a.raw / "run_states.json"
    states = json.loads(states_path.read_text()) if states_path.exists() else {}
    inputs, folders = {}, []
    for seq, src in enumerate(original + newer):
        new = seq >= len(original)
        name, run = src["batch"], src.get("run_id","")
        if not re.fullmatch("[A-Za-z0-9_-]+",name):
            raise ValueError("Invalid plan basename")
        path = a.plans/(name+".csv")
        rows = read_csv(path)
        indexed = {key(c):c for c in rows}
        if len(indexed) != len(rows) or len(rows) != int(src["entries"]):
            raise ValueError(f"Plan manifest mismatch in {name}")
        if new:
            if indexed.keys() - all_rows.keys():
                raise ValueError(f"New checkpoint in restart {name}")
            if indexed.keys() & restart.keys():
                raise ValueError(f"Duplicate restart for {name}")
            restart.update({k:src for k in indexed})
        else:
            if indexed.keys() & all_rows.keys():
                raise ValueError(f"Repeated original checkpoint in {name}")
            all_rows.update({k:dict(c,batch=name) for k,c in indexed.items()})
        attempt = src.get("attempt") or "1"
        folder = f"{run}-{attempt}" if run else ""
        recs = []
        if folder:
            for path in sorted((a.raw/folder).glob("[0-9]*/record.json"),key=lambda p:int(p.parent.name)):
                row = rows[int(path.parent.name)]
                r = inspect(path,row,src,inputs)
                prior = history[key(row)]
                combined = attach_spectra(r, prior)
                prior.append(combined)
                recs.append(combined)
        state = states.get(run, {})
        status = state.get("state") or src.get("status") or ("submitted" if run else "planned")
        if len(recs)==len(rows):
            status = "all records"
        elif recs:
            status = "partial"
        elif not new and all(k in restart for k in indexed):
            status = "superseded"
        elif not new:
            status = state.get("state") or src.get("status") or "no records"
        location=f"{ROOT}/results/{folder}/" if folder and recs and state.get("saved",True) else ""
        result_url=f"{GH}/tree/results/ww-standard-{folder}/{location}" if location else ""
        folders.append(dict(batch=name,phase="restart" if new else "original",run_id=run,
                            folder=folder, status=status, action_state=state.get("state",""),
                            artifact_sha256=state.get("digest",""), planned=len(rows), **coverage(recs),
                            reused_pairs=sum(r["reused"] for r in recs),
                            new_matrix_rows=sum(r["rows"] for r in recs if not r["reused"]),
                            actions_url=f"{GH}/actions/runs/{run}" if run else "",
                            results_path=location,results_url=result_url))
    chosen,exceptions,groups,families={},{},defaultdict(list),defaultdict(list)
    for k,c in all_rows.items():
        groups[c["family"],c["model"]].append(k)
        families[c["family"]].append(k)
        if k not in history:
            continue
        # Rank solely by data coverage. Retain the first equivalent result.
        records=history[k]
        best=max(records,key=lambda r:(bool(r["ppl"] and r["rows"]),bool(r["rows"]),bool(r["ppl"])))
        chosen[k] = best
        src=restart.get(k,{})
        for r in records:
            if not r["flags"] and not r["reason"] and not r["reused"]:
                continue
            label = ("both" if r["rows"] and r["ppl"] else "matrices_without_test" if r["rows"]
                     else "test_without_matrices" if r["ppl"] else "skipped" if r["preflight"]=="skipped" else "no_measurements")
            exceptions[r["folder"],r["index"]] = dict(family=c["family"],model=c["model"],step=k[-1],unit=c["unit"],repo=k[0],sha=k[1],
                folder=r["folder"],index=r["index"],coverage=label,selected=int(r is best),
                matrix_source=r["reuse"] if r["reused"] else "",
                test_ppl=r["ppl"],matrix_rows=r["rows"],flagged_rows=sum(r["flags"].values()),
                matrix_flags=" / ".join(f"{n} × {s}" for s,n in sorted(r["flags"].items())),reason=r["reason"],
                restart_batch=src.get("batch",""),restart_run=src.get("run_id",""))
    def stats(keys):
        pending=[k for k in keys if k in restart and not any(r["folder"].startswith(restart[k]["run_id"]+"-") for r in history.get(k,()))]
        return dict(planned=len(keys),**coverage([chosen[k] for k in keys if k in chosen]),
                    no_record=sum(k not in chosen for k in keys),
                    restart_planned=sum(not restart[k]["run_id"] for k in pending),
                    restart_submitted=sum(bool(restart[k]["run_id"]) for k in pending))
    checkpoints=[]
    for k,c in all_rows.items():
        r=chosen.get(k)
        src=restart.get(k,{})
        coverage_state = ("no_record" if not r else "paired" if r["rows"] and r["ppl"]
                          else "matrices_only" if r["rows"] else "test_only" if r["ppl"] else "no_measurements")
        checkpoints.append(dict(family=c["family"],model=c["model"],nominal_M=c["nominal_M"],
                unit=c["unit"],step=k[2],repo=k[0],sha=k[1],original_batch=c["batch"],
                coverage=coverage_state,selected_record=f"{r['folder']}/{r['index']}" if r else "",
                matrix_source=r["reuse"] if r and r["reused"] else "",
                inventory_checked=r["inventory_checked"] if r else False,
                test_ppl=r["ppl"] if r else None, matrix_rows=r["rows"] if r else 0,
                flagged_rows=sum(r["flags"].values()) if r else 0,
                reason=r["reason"] if r else "",restart_batch=src.get("batch",""),
                restart_run=src.get("run_id","")))
    write_csv(a.out/"checkpoints.csv",checkpoints)
    models=[]
    for (fam,model),keys in sorted(groups.items()):
        c=all_rows[keys[0]]
        models.append(dict(family=fam,model=model,nominal_M=c['nominal_M'],unit=c['unit'],
                           first_step=min(k[-1] for k in keys),last_step=max(k[-1] for k in keys),
                           **stats(keys),source_batches=compact(all_rows[k]["batch"] for k in keys),
                           result_folders=compact(r["folder"] for k in keys for r in history.get(k,())),
                           restart_batches=compact(restart[k]["batch"] for k in keys if k in restart),
                           restart_ids=compact(restart[k]["run_id"] for k in keys if k in restart)))
    write_csv(a.out/"models.csv",models)
    write_csv(a.out/"folders.csv",folders)
    write_csv(a.out/"exceptions.csv",list(exceptions.values()),"family model step unit repo sha folder index coverage selected matrix_source test_ppl matrix_rows flagged_rows matrix_flags reason restart_batch restart_run".split())
    total=stats(all_rows)
    print(total)
    now=datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    unresolved=Counter(missing_reason(r) for r in chosen.values() if not (r["ppl"] and r["rows"]))
    reasons=" · ".join(f"{problem.capitalize()} ({count:,})" for problem,count in unresolved.most_common())
    lines=["# WeightWatcher checkpoint coverage", "", f"Snapshot {now}. Each checkpoint is counted once by repository, commit and step or epoch.",
           "", f"**{total['both']:,} of {total['planned']:,}** entries have a verified test perplexity and matching MLE and Slope-MP rows. "
           f"{total['matrices_no_test']:,} have matrices without a test score, "
           + (f"{total['test_no_matrices']:,} have a test score alone, " if total['test_no_matrices'] else "") +
           f"{total['neither']:,} returned neither and {total['no_record']:,} have no saved record yet.",
           *(["", "**Incomplete measurements**", "", reasons] if reasons else []),
           "", f"Across {total['matrix_rows']:,} matrix and estimator rows, {total['flagged_rows']:,} diagnostics were flagged in {total['checkpoints_with_flags']:,} checkpoints. "
           "Flags remain visible even when both measurements exist.",
           "", "[Models and training runs](models.csv) · [Plans, folders and Actions runs](folders.csv) · [All checkpoints](checkpoints.csv) · [Exceptions and matrix flags](exceptions.csv)",
           "", "BBO-Pile scores measure transfer from optimization sequences to English text. Keep them separate from language-model runs. Dynamic ALiBi uses the publisher’s evaluation scale of 1. Its original spectra retain the packed gate and up projection.",
           "", "## Coverage by family", "",
           "| Family | Planned | Both | Matrices only | PPL only | Neither | No record | Flagged rows |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f,keys in sorted(families.items()):
        n=stats(keys)
        lines.append(f"| {f} | {len(keys):,} | {n['both']:,} | {n['matrices_no_test']:,} | {n['test_no_matrices']:,} | {n['neither']:,} | {n['no_record']:,} | {n['flagged_rows']:,} |")
    lines.extend(["", "## Run folders", "", "Links open the saved results on each run’s branch. A partial folder contains only the saved subset. Submitted runs may be waiting or active. Folder counts can include retries.", "",
                  "| Plan | Actions run | Results | Records / planned | Both | Status |","|---|---|---|---:|---:|---|"])
    for f in folders:
        run=f"[{f['run_id']}]({f['actions_url']})" if f["run_id"] else "—"
        link=f"[Folder]({f['results_url']})" if f["results_url"] else "—"
        lines.append(f"| [{f['batch']}]({f['batch']}.csv) | {run} | {link} | {f['records']:,} / {f['planned']:,} | {f['both']:,} | {f['status']} |")
    lines.extend(["", "## Checks", "", "Test perplexity is recomputed from saved negative log likelihoods on 16,384 disjoint targets. Each recorded projection must have one MLE and one Slope-MP row. Coverage measures row availability. It does not certify every fit or every layer. A missing optional training corpus does not invalidate test perplexity.", "",
                  "A scoring retry can reuse earlier matrix rows only for the exact checkpoint when the source, expected and downloaded weight digests match. The folder table separates these pairs from newly computed rows. A skipped retry preserves any earlier spectral measurements.", "",
                  "The checkpoint table retains the first result with the most complete measurement coverage. Score magnitude and fit quality never select a result. In the exceptions file, `selected` identifies the attempt counted above. See individual records for per-window values and the corresponding Parquet files for all fit diagnostics.", ""])
    (a.out/"STATUS.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans",type=Path,default=Path(__file__).parent)
    p.add_argument("--raw",type=Path,default=Path("raw"))
    p.add_argument("--out",type=Path,default=Path("ledger/out"))
    p.add_argument("--restart",type=Path)
    main(p.parse_args())
