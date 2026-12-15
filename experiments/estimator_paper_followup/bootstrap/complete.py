"""Recompute only conventional seed batches missing from the VGG archives."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from audit import digest, draws, read
from replay import conventional

MISSING = {"vgg13-fc1-full": (4, 5, 6, 7), "vgg19-fc2-trimmed": (6, 7)}


def inputs(src, label, seed, count):
    assert seed in MISSING[label]
    model, fc, version = label.split("-")
    common = src / f"thamm-common-null-{label}"
    s = read(common / "summary.json")
    x = np.sort(np.load(src/f"htsr-{model}"/f"{fc}.npy", allow_pickle=False))
    if version == "trimmed":
        x = x[:-1]
    assert digest(x) == s["input_sha256"]
    with (common / "sharp_refits.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if int(r["batch"]) == seed]
    assert len(refs) == 360
    return s, refs, draws(x, s["conventional_null"], seed, count)


def run(src, out, label, seed):
    s, refs, stream = inputs(src, label, seed, 360)
    out.mkdir(exist_ok=True, parents=True)
    distances, matches = [], 0
    with (out / "refits.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["seed","replicate","sample_sha256","reference_hash_match","D"])
        for i, y in enumerate(stream):
            assert i == int(refs[i]["rep"])
            sha = digest(y)
            same = sha == refs[i]["sample_sha256"]
            matches += int(same)
            d = conventional(y)
            assert np.isfinite(d) and 0 <= d <= 1
            distances.append(d)
            writer.writerow([seed,i,sha,same,d])
            if (i+1) % 10 == 0:
                fp.flush()
                print(label,seed,i+1,"of 360",flush=True)
    assert len(distances) == 360
    np.save(out / f"ID{seed}.npy", np.sort(distances))
    metadata = dict(s["conventional_null"], input_sha256=s["input_sha256"],
                    seed=seed, draws=len(distances), matched_hashes=matches)
    (out/"summary.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
