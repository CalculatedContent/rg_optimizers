"""Compare archived projections with the public WeightWatcher API on original shards."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import weightwatcher as ww
from weights import _download  # Only for SHA-verified transport of the original file.

HERE = Path(__file__).resolve().parent
group = sys.argv[1]
folder, blocks, roles = json.loads((HERE / "sample.json").read_text())[group]
archive = HERE.parent / folder
src = archive / "shards" / group
out = Path("out") / group
out.mkdir(parents=True, exist_ok=True)
model = Path("checkpoint").resolve()
model.mkdir(exist_ok=False)
with (src / "fits.csv").open() as f:
    rows = {r["matrix"].removesuffix(".weight"):r for r in csv.DictReader(f)
            if r["role"] in list(roles) and r["matrix"].endswith(".weight")
            and int(re.search(r"\.(\d+)\.", r["matrix"])[1]) in blocks}
assert rows
key, = {r["key"] for r in rows.values()}
file, = {r["file"] for r in rows.values()}
meta = json.loads((archive / "models.lock.json").read_text())[key]
assert {r["revision"] for r in rows.values()} == {meta["sha"]}
assert {r["repo"] for r in rows.values()} == {meta["repo"]}
assert Path(file).name == file and file.endswith(".safetensors")
digest = meta["sha256"][file]
assert digest
_download(meta["repo"], meta["sha"], file, model / file, meta["sizes"][file], digest)
print("Verified", digest, ww.__file__, os.getenv("WW_SHA"))
watcher = ww.WeightWatcher(model=str(model))
desc = watcher.describe()
desc.to_csv(out / "describe.csv", index=False)
print(desc.head(3).to_string(), len(desc), list(rows))
def match(record):
    names = {str(record.get(field, "")).removesuffix(".weight") for field in ("name","longname")}
    hits = names.intersection(rows)
    assert len(hits) <= 1
    return next(iter(hits), None)
by_id = {int(d["layer_id"]):match(d) for d in desc.to_dict("records") if match(d)}
print("Selection", by_id)
assert len(by_id) == len(rows) < len(desc) and set(by_id.values()) == set(rows)
ids = sorted(by_id)
info = dict(repo=meta["repo"], revision=meta["sha"], file=file, sha256=digest,
            weightwatcher=os.getenv("WW_SHA"), selection=by_id, available=len(desc))
(out / "selection.json").write_text(json.dumps(info, indent=2)+"\n")
for repeat in (1, 2):
    for package in ("ww", "sharp_mp"):
        print("Calling WeightWatcher.analyze", package, ids, repeat)
        start = time.monotonic()
        df = watcher.analyze(layers=ids.copy(), pl_package=package, plot=False)
        df.to_csv(out / f"{package}_{repeat}.csv", index=False)
        print(df[["layer_id","name","M","N","alpha","xmin","num_pl_spikes","D","status"]].to_string(), time.monotonic()-start)
        assert sorted(df.layer_id.tolist()) == ids
        for d in df.to_dict("records"):
            name = by_id[int(d["layer_id"])]
            assert match(d) == name
            r = rows[name]
            assert [d["M"],d["N"]] == sorted([int(r["rows"]),int(r["cols"])])
print("Checking spectra with get_ESD")
esds = {}
with np.load(src / "spectra.npz", allow_pickle=False) as archive_esds:
    for i in ids:
        row = rows[by_id[i]]
        old = archive_esds[row["spectrum"]]
        assert hashlib.sha256(old.tobytes()).hexdigest() == row["spectrum_sha256"]
        x = np.sort(np.asarray(watcher.get_ESD(layer=i),dtype=float))
        assert x.shape == old.shape
        print(i, "Normalized spectral discrepancy", np.max(np.abs(x-old))/old.max())
        esds[row["spectrum"]] = x
np.savez_compressed(out / "esds.npz", **esds)
