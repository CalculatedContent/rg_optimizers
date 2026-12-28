"""One Open-Sci C4 training trajectory with the standard WW collector."""
import hashlib
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import campaign as c

OUT = Path("out")
PLAN = "opensci_c4_130m"
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
TARGET = "6ef96c9bc5a648c4c05128d58cbc20fe565aa0cda605ea6667df47d9da05a8d5"
LABELS = "939842e7f4d1d5289aa134a89817f1548d740510248645647fb2928d74743612"


def plan():
    rows, conf = c.plan(PLAN)
    assert [r["step"] for r in rows] == list(range(2000, 72001, 2000))
    assert conf["release"]["step"] is None and conf["release"]["tag"] == "main"
    rows.append(conf["release"])
    assert len({r["repo"] for r in rows}) == 1
    for field, size in (("sha", 40), ("expected_lfs", 64)):
        assert len({r[field] for r in rows}) == 37
        assert all(re.fullmatch("[0-9a-f]{%d}" % size, r[field]) for r in rows)
    assert all(r["context"] == "256" and r["sha"] == r["revision"] for r in rows)
    assert c.SVD_METHOD == "fast"
    return rows, conf


def collect(rows, conf, shard):
    import measure
    load, score = measure.load, c.score_split

    def checked_load(r, *args):
        model, tok, project = load(r, *args)
        assert r["weights_sha256"] == r["expected_lfs"] and r["tokenizer_sha256"] == TOKENIZER
        # Canonical forward tensors also detect repackaged duplicates across releases.
        h = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            h.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        r["tensor_sha256"] = h.hexdigest()
        return model, tok, project

    def checked_score(*args):
        s = score(*args)
        assert s["target_sha"] == TARGET and s["labels_sha"] == LABELS
        return s

    with patch.object(measure, "load", checked_load), patch.object(c, "score_split", checked_score):
        for i in range(shard, len(rows), 10):
            c.worker(rows[i], conf, i, OUT)


def report(rows):
    import numpy as np
    import pandas as pd
    summary = c.summarize(rows, OUT)
    detail, means, score_rows, tables = [], [], [], []
    for i, row in enumerate(rows):
        folder = OUT / str(i)
        if not (folder / "record.json").is_file() or not (folder / "metrics.parquet").is_file():
            print("MISSING", row["tag"])
            continue
        rec = json.loads((folder / "record.json").read_text())
        r, s = rec["checkpoint"], rec["scores"]["test"]
        assert rec["ww_commit"] == c.WW and rec["preflight"] == "passed"
        assert r["sha"] == row["sha"] and r["weights_sha256"] == row["expected_lfs"]
        assert r["tokenizer_sha256"] == TOKENIZER and s["target_sha"] == TARGET and s["labels_sha"] == LABELS
        c.check_score(s, 256)
        df = pd.read_parquet(folder / "metrics.parquet")
        assert c.check_inventory(r, df) == 155 and len(df) == 310
        assert set(df.ww_svd_method) == {"fast"} and set(df.ww_svd_backend) == {"cpu"}
        item = dict(tag=row["tag"], step=row["step"], revision=row["sha"], tensor_sha256=r["tensor_sha256"],
                    test_loss=s["loss"], test_ppl=s["ppl"], flags=int(df.ww_error.ne("").sum()))
        detail.append(item)
        score_rows.append(dict(tag=row["tag"], test=s, weights=r["weights_sha256"], tokenizer=r["tokenizer_sha256"]))
        cols = ["ww_block","ww_role","ww_estimator","alpha","gram_effective_rank","status","ww_error","num_traps","ERG_gap","D","xmin","xmax"]
        tables.append(df[cols].assign(tag=row["tag"], step=row["step"], test_ppl=s["ppl"]))
        for estimator, g in df.groupby("ww_estimator"):
            assert len(g) == 155
            for scope, group in [("K", g[g.ww_role=="K"]), ("Q", g[g.ww_role=="Q"]),
                                 ("K+Q", g[g.ww_role.isin(["K","Q"])]),
                                 ("projections", g[g.ww_block >= 0]), ("native", g)]:
                good = group[group.status.eq("success") & np.isfinite(group.alpha) & (group.alpha > 1)]
                w = good[np.isfinite(good.gram_effective_rank) & (good.gram_effective_rank > 0)]
                weighted = np.average(w.alpha, weights=w.gram_effective_rank) if len(w) else np.nan
                means.append(dict(tag=row["tag"], step=row["step"], test_ppl=s["ppl"], estimator=estimator,
                                  scope=scope, expected=len(group), valid=len(good), weighted_valid=len(w),
                                  mean=good.alpha.mean(), gram_weighted=weighted, layer_sd=good.alpha.std()))
        print("CHECKED", item)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(OUT / "spectra.csv.gz", index=False, compression={"method":"gzip","mtime":0})
        (OUT / "scores.json").write_text(json.dumps(score_rows, indent=2)+"\n")
    for file, data in (("checked", detail), ("means", means)):
        frame = pd.DataFrame(data)
        if len(frame):
            frame["step"] = frame.step.astype("Int64")
        frame.to_csv(OUT / (file + ".csv"), index=False)
    print("Verified", len(detail), "of", len(rows), "distinct forward states", len({v["tensor_sha256"] for v in detail}))
    return len(detail) == len(summary) and all(summary.preflight == "passed")


if __name__ == "__main__":
    rows, conf = plan()
    if sys.argv[1] == "collect":
        collect(rows, conf, int(sys.argv[2]))
    elif sys.argv[1] == "report":
        if not report(rows):
            raise SystemExit("Coverage incomplete. See summary.csv.")
    else:
        print(len(rows), "pinned releases")
