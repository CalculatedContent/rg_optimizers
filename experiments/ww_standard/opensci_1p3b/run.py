"""Collect only pinned Open-Sci 1.3B checkpoints with the same scoring gate."""
import hashlib
import json
import re
import sys
import time
import subprocess
import shutil
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign as c
from opensci_c4_series import TOKENIZER, TARGET, LABELS

PLAN = json.loads((HERE / "plan.json").read_text())
OUT = Path("out")


def plans():
    c.test_source(PLAN)
    assert c.SVD_METHOD == "fast" and c.WW == "1bdc370e446a772f0c77f62ea8905817bab9ccc9"
    grouped = {}
    for name, source in PLAN["series"].items():
        main, = [v["sha"] for v in source["rows"] if v["tag"] == "main"]
        rows = []
        for v in source["rows"]:
            tag = v["tag"]
            step = None if tag == "main" else int(tag.removeprefix("iter_"))
            assert re.fullmatch("[0-9a-f]{40}", v["sha"])
            assert re.fullmatch("[0-9a-f]{64}", v["expected_lfs"])
            rows.append(dict(**v, family="Open-Sci", model="open-sci-1p3b-"+name,
                             dataset=source["label"], nominal_M="1300", group="pretraining",
                             repo=source["repo"], main=main, revision=v["sha"], step=step,
                             unit="release" if step is None else "step", available=str(len(source["rows"])-1),
                             subdir="", raw="", token_repo="", token_sha="", token_dir="",
                             bos="", bosspec="", context="256"))
        expected = list(range(2000,72001,2000))
        missing = [int(v["tag"].split("_")[1]) for v in source["unavailable"]]
        assert [r["step"] for r in rows] == [s for s in expected if s not in missing] + [None]
        assert source["warmup"] in (10000, 20000, 25000)
        assert source["repo"].startswith("open-sci/open-sci-ref-v0.01-1.3b-")
        assert source["release_step"] == 72661
        assert all(re.fullmatch("[0-9a-f]{40}", r["config_blob"]) for r in rows)
        grouped[name] = rows
    assert len(grouped) == 9 and sum(map(len,grouped.values())) == PLAN["total"] == 333
    assert len({r["expected_lfs"] for rows in grouped.values() for r in rows}) == PLAN["total"]
    assert len({r["sha"] for rows in grouped.values() for r in rows}) == PLAN["total"]
    return grouped


def measure_one(item):
    import measure
    import adapter1300
    import opensci
    import requests
    import torch
    import pandas as pd
    from audit import _check_record, _check_matrices
    torch.set_num_threads(1)
    name, i = item
    pin = plans()[name][i]
    r = dict(pin)
    load, score = measure.load, c.score_split

    def checked_load(row, tmp):
        for attempt in range(3):
            try:
                folder = tmp / str(attempt)
                folder.mkdir()
                model, tok, project = load(row, folder)
                break
            except (requests.RequestException, OSError):
                shutil.rmtree(folder, ignore_errors=True)
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        assert row["weights_sha256"] == row["expected_lfs"] and row["tokenizer_sha256"] == TOKENIZER
        cfg = (folder / "weights/config.json").read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(cfg) + cfg).hexdigest() == row["config_blob"]
        suffix = json.loads(cfg).get("_name_or_path", "").rsplit("/",1)[-1]
        row["publisher_iteration"] = suffix
        assert suffix == ("iter_0072661" if row["tag"] == "main" else row["tag"]), (suffix, row["tag"])
        assert model.config.intermediate_size == 5440
        row["parameter_count"] = sum(p.numel() for p in model.parameters())
        assert 1_300_000_000 < row["parameter_count"] < 1_320_000_000
        h = hashlib.sha256()
        for key, t in sorted(model.state_dict().items()):
            h.update(json.dumps([key, list(t.shape), str(t.dtype)]).encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        row["tensor_sha256"] = h.hexdigest()
        return model, tok, project

    def checked_score(*args):
        for attempt in range(3):
            try:
                s = score(*args)
                break
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        assert s["target_sha"] == TARGET and s["labels_sha"] == LABELS
        return s

    analyze = c.analyze_matrices

    def after_score(row, model, projections, out, issues):
        # FP32 evaluation is complete. Restore exact BF16 source values for the WW CPU pass.
        if model.source_bf16:
            model.bfloat16()
        return analyze(row, model, projections, out, issues)

    root = OUT / name
    with (patch.object(opensci, "load", adapter1300.load),
          patch.object(measure, "load", checked_load),
          patch.object(c, "score_split", checked_score),
          patch.object(c, "analyze_matrices", after_score)):
        c.worker(r, PLAN, i, root)
    rec = json.loads((root / str(i) / "record.json").read_text())
    print("RETURN", name, i, r["tag"], rec["preflight"], rec["rows"],
          rec["scores"].get("test", {}).get("ppl"), rec.get("issues"), flush=True)
    _check_record(pin, rec)
    _check_matrices(rec, pd.read_parquet(root / str(i) / "metrics.parquet"))
    print("AUDITED", name, i, r["tag"], flush=True)


def shards(groups):
    # Release jobs first. Numbered jobs handle at most three checkpoints per runner.
    names = list(groups)
    batches = [[(name, 36)] for name in names]
    for first in range(33, -1, -3):
        for name in names:
            batches.append([(name, i) for i in range(first + 2, first - 1, -1)])
    all_items = [item for batch in batches for item in batch]
    expected = [(name, i) for name, pins in groups.items() for i in range(len(pins))]
    assert sorted(all_items) == sorted(expected) and len(batches) == 117
    return batches


def run(items, key):
    OUT.mkdir(exist_ok=True)
    failed = []
    try:
        for name, i in items:
            dest = OUT / name / str(i)
            assert not dest.exists()
            # A fresh child releases the previous model and solver memory between saves.
            job = subprocess.run([sys.executable, __file__, "one", name, str(i)])
            if job.returncode:
                failed.append((name, i))
        print("COMPLETE", len(items)-len(failed), "/", len(items), "unresolved", failed, flush=True)
        if failed:
            raise RuntimeError("Missing score or matrix return. See each record.")
    finally:
        files = sorted(p for p in OUT.rglob("*") if p.is_file())
        (OUT / ("manifest-"+str(key)+".sha256")).write_text("".join(
            hashlib.sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(OUT))+"\n" for p in files))


if __name__ == "__main__":
    groups = plans()
    batches = shards(groups)
    if sys.argv[1] == "plan":
        for name, rows in groups.items():
            print(name, len(rows), rows[0]["tag"], rows[-1]["tag"])
    elif sys.argv[1] == "one":
        measure_one((sys.argv[2], int(sys.argv[3])))
    elif sys.argv[1] == "collect":
        shard = int(sys.argv[2])
        run(batches[shard], shard)
    else:
        raise ValueError("Unknown task")
