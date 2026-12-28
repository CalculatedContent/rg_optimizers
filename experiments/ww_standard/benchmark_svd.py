"""One-checkpoint paired CPU benchmark. Run from experiments/ww_standard."""
import gc
import hashlib
import importlib
import json
import os
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter as clock
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import weightwatcher as ww
from weightwatcher import RMT_Util as rmt

import campaign
import measure
from inventory import check_inventory

# Open-Sci row from ww_newfamilies/plan.csv at 632eb8630009a45853b32b9cd630e4a9f0208d08.
# Use our current 64 x 256 test, then independently replay the prior 16 x 1024 validation.
PIN = {
    "family": "Open-Sci",
    "model": "open-sci-130m",
    "nominal_M": "130",
    "group": "pretraining",
    "repo": "open-sci/open-sci-ref-v0.01-0.13b-c4-300B-4096-warmup25000-lr0.006-2",
    "main": "565aec00ace141f60fb72245a8de548cfba894e9",
    "sha": "d839b2be84ec4fbf646185db20a4ec894e2ed305",
    "step": 72000,
    "tag": "iter_0072000",
    "unit": "step",
    "available": "36",
    "subdir": "",
    "raw": "",
    "revision": "d839b2be84ec4fbf646185db20a4ec894e2ed305",
    "token_repo": "",
    "token_sha": "",
    "token_dir": "",
    "bos": "",
    "bosspec": "",
    "context": "256",
    "expected_lfs": "6b1f80b18ad2e4d0c1ddae23ce1bf3c3284cdef90f560e9d0a5ac5c5e7302cb8"
}
ROOT = Path("benchmark-out")
CORE = importlib.import_module("weightwatcher.weightwatcher")
ORDER = ("accurate", "fast", "fast", "accurate")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run_pass(index, method, model, project, record):
    dest = ROOT / f"{index}-{method}"
    dest.mkdir()
    issues, matrix_times, spectra = [], [], []
    original_fit = campaign.fit
    original_svd = CORE.svd_vals

    def timed_svd(w, *args, **kwargs):
        start = clock()
        values = original_svd(w, *args, **kwargs)
        elapsed = clock() - start
        spectra.append((kwargs.get("method"), elapsed, len(values),
                        hashlib.sha256(values.tobytes()).hexdigest()))
        return values

    def timed_fit(tensor, block, role):
        before = len(spectra)
        start = clock()
        try:
            return original_fit(tensor, block, role)
        finally:
            elapsed = clock() - start
            calls = spectra[before:]
            matrix_times.append(dict(block=block, role=role, seconds=elapsed,
                                     svd_s=sum(x[1] for x in calls), calls=len(calls)))
            if len(matrix_times) % 40 == 0:
                print("PASS", index, method, "completed matrices", len(matrix_times))

    gc.collect()
    with patch.object(campaign, "SVD_METHOD", method), patch.object(campaign, "fit", timed_fit), \
            patch.object(CORE, "svd_vals", timed_svd):
        start = clock()
        count = campaign.analyze_matrices(record, model, project, dest, issues)
        wall = clock() - start

    data = pd.read_parquet(dest / "metrics.parquet")
    pd.DataFrame(matrix_times).to_csv(dest / "matrix_times.csv", index=False)
    save(dest / "spectra.json", spectra)
    assert count == len(data) == 310 and check_inventory(record, data) == 155
    assert len(matrix_times) == 155 and all(x["calls"] >= 2 for x in matrix_times)
    assert all(x[0] == method for x in spectra)
    assert set(data.ww_svd_backend) == {"cpu"} and set(data.ww_svd_method) == {method}
    metrics = dict(index=index, method=method, wall_s=wall, calls=len(spectra),
                   svd_s=sum(x[1] for x in spectra),
                   matrix_s=sum(x["seconds"] for x in matrix_times),
                   flagged=int(data.ww_error.ne("").sum()), issues=issues,
                   valid={k: int((v.status.eq("success") & np.isfinite(v.alpha) & (v.alpha > 1)).sum())
                          for k, v in data.groupby("ww_estimator")})
    print("PASS_RESULT", json.dumps(metrics))
    save(dest / "pass.json", metrics)
    return metrics, data, [x[3] for x in spectra]


def main():
    ROOT.mkdir()
    assert campaign.SVD_METHOD == "fast" and ww.__version__ == "0.9.5"
    assert campaign.WW == os.environ["WW_REF"]
    assert rmt._svd_vals_fast is rmt._svd_vals_accurate
    record = PIN.copy()
    conf = json.loads(Path("example.json").read_text())
    t = clock()
    with tempfile.TemporaryDirectory() as tmp:
        model, tok, project = measure.load(record, Path(tmp))
    load_s = clock() - t
    assert record["config_sha256"] == "97da50c5ec26dfb99d95ef39d08dfd1bc6d301281913a4bffa651e8f1896f131"
    assert record["tokenizer_sha256"] == "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
    assert record["weights_sha256"] == PIN["expected_lfs"]
    model.eval()
    t = clock()
    test = campaign.score_split(model, tok, record, campaign.test_source(conf))
    test_s = clock() - t
    print("TEST", test["loss"], test["ppl"], "seconds", test_s)
    t = clock()
    valid = campaign.score_split(model, tok, dict(record, context="1024"), conf["splits"]["validation"])
    valid_s = clock() - t
    assert valid["target_sha"] == "cce42115c594e749e1f842694951ea88b2f5c70c44972d737059b2fda770d84a"
    assert valid["labels_sha"] == "d6228f9b556b4120772374242fa46e647f2e3d521b88606bf6a6067b4014ea73"
    assert test["labels_sha"] != valid["labels_sha"]
    assert torch.get_num_threads() == 1
    print("VALIDATION", valid["loss"], valid["ppl"], "seconds", valid_s)
    save(ROOT / "scores.json", dict(test=test, validation=valid))
    # Warm both code paths on one key from the same checkpoint before timing.
    block, role, weight = next(iter(project(model)))
    for method in ORDER[:2]:
        with patch.object(campaign, "SVD_METHOD", method):
            campaign.fit(weight, block, role)
    passes, reference, hashes = [], None, None
    cols = ["ww_block", "ww_role", "ww_estimator", "ww_seed", "status", "ww_error",
            "alpha", "ERG_gap", "num_traps", "gram_effective_rank", "xmin", "xmax", "D"]
    for i, method in enumerate(ORDER, 1):
        metrics, df, digests = run_pass(i, method, model, project, record)
        if reference is None:
            reference, hashes = df[cols], digests
            save(ROOT / "checkpoint.json", record)
        metrics["spectra_identical"] = digests == hashes
        metrics["changed_columns"] = [k for k in cols if not df[k].equals(reference[k])]
        passes.append(metrics)

    times = {}
    for key in ("wall_s", "matrix_s", "svd_s"):
        a, b = [mean(p[key] for p in passes if p["method"] == m) for m in ORDER[:2]]
        times[key] = dict(accurate=a, fast=b, fast_time_change_pct=(b/a-1)*100, speedup=a/b)
    result = dict(code=os.environ["GITHUB_SHA"], ww=campaign.WW, checkpoint=record["sha"],
                  cpu=next(s.split(":",1)[-1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                           if s.startswith("model name")),
                  threads=torch.get_num_threads(), load_s=load_s, test_s=test_s, validation_s=valid_s,
                  test_loss=test["loss"], test_ppl=test["ppl"], validation_ppl=valid["ppl"],
                  passes=passes, means=times)
    save(ROOT / "result.json", result)
    print("RESULT", json.dumps(result))
    print("SCORES", json.dumps(dict(test=test, validation=valid)))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print("## Open-Sci 130M at step 72,000\n", file=out)
        print("155 matrices per pass, including the tied embedding once. Loading and scoring timed separately.\n", file=out)
        print("|Pass|SVD method|Full analysis (s)|SVD only (s)|Flagged rows|", file=out)
        print("|---|---|---:|---:|---:|", file=out)
        for p in passes:
            print(f"|{p['index']}|{p['method']}|{p['wall_s']:.3f}|{p['svd_s']:.3f}|{p['flagged']}|", file=out)
        print(f"\nMean full analysis time changed by {times['wall_s']['fast_time_change_pct']:+.2f}% with fast.", file=out)
    assert all(p["spectra_identical"] and not p["changed_columns"] for p in passes)


if __name__ == "__main__":
    main()
