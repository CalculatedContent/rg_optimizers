"""Export confidence × clipped tail-fraction averages for all full NanoGPT runs."""
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile

FIELDS = ("run", "step", "tokens_seen", "valid_matrices", "total_matrices",
          "fixed_alpha_conf_k_over_M", "train_minibatch_ppl", "val_ppl", "test_ppl")


def checkpoint(run, r, training):
    step = r["step"]
    v = r["validation"]
    if (step, r["tokens_seen"]) != (v["step"], v["tokens_seen"]):
        raise ValueError("Validation checkpoint mismatch")
    layers = r["layers"]
    if len({x["matrix_name"] for x in layers}) != len(layers):
        raise ValueError("Duplicate matrix")
    parts, weights = [], []
    for row in layers:
        if row["clipped_fit_status"] != "success":
            continue
        a, d, k = (row[f + "_clip_xmax"] for f in ("alpha", "D", "n_tail"))
        m = min(row["shape"])
        if not (math.isfinite(a) and a > 0 and 0 <= d <= 1 and 0 < k <= m):
            continue
        w = (k / m) / (d + 0.02)
        parts.append(a*w)
        weights.append(w)
    alpha = math.fsum(parts)/math.fsum(weights) if weights else None
    return (run, step, r["tokens_seen"], len(weights), len(layers), alpha,
            training.get((step, r["tokens_seen"])), v["val_perplexity"], None)


def export(names, read, prefix, out):
    rows = []
    paths = sorted(p for p in names if p.startswith(prefix) and "/tracking/measurements/" in p and p.endswith(".json"))
    for run in sorted({p[len(prefix):].split("/")[0] for p in paths}):
        base = prefix + run + "/"
        logs = base + "metrics.jsonl"
        train = {}
        if logs in names:
            for line in read(logs).splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    raise ValueError("Incomplete training log; retry export")
                if r.get("kind") == "train" and math.isfinite(r["train_nll"]) and r["train_nll"] < 709:
                    train[(r["step"], r["tokens_seen"])] = math.exp(r["train_nll"])
        for p in paths:
            if p.startswith(base):
                rows.append(checkpoint(run, json.loads(read(p)), train))
    if not rows:
        raise SystemExit("No completed full-run WeightWatcher measurements in this source.")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for row in sorted(rows):
        writer.writerow([format(v, ".9f") if isinstance(v,float) else v for v in row])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False) as f:
        f.write(buf.getvalue())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, out)
    print("Saved " + str(out), file=sys.stderr)
    sys.stdout.write(buf.getvalue())


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    if source.is_file():
        with tarfile.open(source,"r:gz") as tar:
            # Read the compressed stream once in physical order.
            data = {}
            for m in tar:
                if m.isfile() and (m.name.endswith("/metrics.jsonl") or "/tracking/measurements/" in m.name) and "/runs/full/" in m.name:
                    data[m.name] = tar.extractfile(m).read()
            export(set(data),data.__getitem__,"campaigns/sgdm-december-grid-v2/runs/full/",out)
    else:
        files = {str(p.relative_to(source)) for pattern in ("runs/full/*/metrics.jsonl","runs/full/*/tracking/measurements/*.json") for p in source.glob(pattern)}
        export(files,lambda p:(source/p).read_bytes(),"runs/full/",out)
