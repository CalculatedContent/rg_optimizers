"""Collect only pinned Open-Sci 400M checkpoints with the same scoring gate."""
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
            rows.append(dict(**v, family="Open-Sci", model="open-sci-400m-"+name,
                             dataset=source["label"], nominal_M="400", group="pretraining",
                             repo=source["repo"], main=main, revision=v["sha"], step=step,
                             unit="release" if step is None else "step", available=str(len(source["rows"])-1),
                             subdir="", raw="", token_repo="", token_sha="", token_dir="",
                             bos="", bosspec="", context="256"))
        expected = list(range(2000,72001,2000))
        missing = [int(v["tag"].split("_")[1]) for v in source["unavailable"]]
        assert [r["step"] for r in rows] == [s for s in expected if s not in missing] + [None]
        assert source["release_step"] == 73243
        assert all(re.fullmatch("[0-9a-f]{40}", r["config_blob"]) for r in rows)
        grouped[name] = rows
    assert len(grouped) == 8 and sum(map(len,grouped.values())) == PLAN["total"] == 282
    assert len({r["expected_lfs"] for rows in grouped.values() for r in rows}) == PLAN["total"]
    assert len({r["sha"] for rows in grouped.values() for r in rows}) == PLAN["total"]
    return grouped


def measure_one(item):
    import measure
    import adapter400
    import opensci
    import requests
    import torch
    torch.set_num_threads(1)
    name, i = item
    r = plans()[name][i]
    load, score = measure.load, c.score_split

    def checked_load(row, tmp):
        for attempt in range(3):
            try:
                folder = tmp / str(attempt)
                folder.mkdir()
                model, tok, project = load(row, folder)
                break
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        assert row["weights_sha256"] == row["expected_lfs"] and row["tokenizer_sha256"] == TOKENIZER
        cfg = (folder / "weights/config.json").read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(cfg) + cfg).hexdigest() == row["config_blob"]
        suffix = json.loads(cfg).get("_name_or_path", "").rsplit("/",1)[-1]
        row["publisher_iteration"] = suffix
        assert suffix == ("iter_0073243" if row["tag"] == "main" else row["tag"]), (suffix, row["tag"])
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

    root = OUT / name
    with patch.object(opensci, "load", adapter400.load), patch.object(measure, "load", checked_load), patch.object(c, "score_split", checked_score):
        c.worker(r, PLAN, i, root)
    rec = json.loads((root / str(i) / "record.json").read_text())
    ok = rec["preflight"] == "passed" and rec["rows"] == 310
    print("RETURN", name, i, r["tag"], rec["preflight"], rec["rows"], rec["scores"].get("test",{}).get("ppl"), flush=True)
    if not ok:
        print("UNRESOLVED", name, i, rec.get("issues"), flush=True)
    return ok


def run(items, key):
    ncpu = len(os.sched_getaffinity(0))
    mem = int(Path("/proc/meminfo").read_text().split("MemTotal:")[1].split()[0]) / (1024**2)
    parallel = 1  # A single 400M model per CPU runner.
    print("RUNNER", ncpu, "CPUs", round(mem,1), "GiB", parallel, "processes", len(items), "checkpoints")
    assert items and len(items) == len(set(items))
    OUT.mkdir(exist_ok=True)
    try:
        with ProcessPoolExecutor(max_workers=parallel) as pool:
            status = list(pool.map(measure_one, items))
        print("COMPLETE", sum(status), "/", len(items))
        if not all(status):
            raise RuntimeError("Missing score or matrix return. See each record.")
    finally:
        files = sorted(p for p in OUT.rglob("*") if p.is_file())
        (OUT / ("manifest-"+str(key)+".sha256")).write_text("".join(
            hashlib.sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(OUT))+"\n" for p in files))


if __name__ == "__main__":
    groups = plans()
    if sys.argv[1] == "plan":
        for name, rows in groups.items():
            print(name, len(rows), rows[0]["tag"], rows[-1]["tag"])
    elif sys.argv[1] == "collect":
        shard = int(sys.argv[2])
        key = list(groups)[shard//2]
        run([(key, i) for i in range(shard%2, len(groups[key]), 2)], shard)

